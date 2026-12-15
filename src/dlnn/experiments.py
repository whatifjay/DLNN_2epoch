"""Actual revised point-model fits and validation-only selection, using the existing networks."""
import ast
import hashlib
import inspect
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from functools import lru_cache
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from dlnn import nets
from dlnn.features import rain_class
from dlnn.paths import ROOT
from dlnn.rain import amount_baselines, amount_scores, category_scores, model_inputs, run_sequence, static_inputs
from dlnn.revision import sha256, write_csv


def configure_cpu():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '2')


def point_arrays(data, family, lead):
    if family == 'MLP':
        return model_inputs(data, lead, include_temperature=False, strict_missing=True).to_numpy('float32')
    if family == 'SimpleRNN':
        return [run_sequence(data, lead).astype('float32'),
                static_inputs(data, lead, include_temperature=False, strict_missing=True).to_numpy('float32')]
    raise ValueError(f'Unsupported point family: {family}')


def take_rows(values, mask):
    return [v[mask] for v in values] if isinstance(values, list) else values[mask]


def train_inner_refit(build, values, target, train, inner_fit, inner_stop, score, seed, training, predictor):
    """The scored model is refitted after epoch selection; callbacks see internal stopping rows only."""
    configure_cpu()
    import keras

    keras.backend.clear_session()
    nets.set_seed(seed)
    probe = build(take_rows(values, inner_fit))
    started = time.perf_counter()
    best, history = nets.fit_early_stopping(probe, take_rows(values, inner_fit), target[inner_fit],
        take_rows(values, inner_stop), target[inner_stop], max_epochs=training['max_epochs'],
        patience=training['patience'], batch_size=training['batch_size'], return_history=True)
    probe_seconds = time.perf_counter() - started
    del probe
    keras.backend.clear_session()
    nets.set_seed(seed)
    model = build(take_rows(values, train))
    started = time.perf_counter()
    model.fit(take_rows(values, train), np.asarray(target[train], 'float32'), epochs=best,
              batch_size=training['batch_size'], verbose=0)
    refit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    prediction = predictor(model, take_rows(values, score))
    inference_seconds = time.perf_counter() - started
    parameters = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    del model
    keras.backend.clear_session()
    return prediction, {'best_epoch': best, 'epochs_run': len(history['loss']), 'history': history,
        'probe_seconds': probe_seconds, 'refit_seconds': refit_seconds, 'inference_seconds': inference_seconds,
        'trainable_parameters': parameters}


def point_fold(data, masks, family, lead, architecture, seed, training, reports, identity):
    """One actual fit, with hash-verified immutable cache. Data contains fitting/scored validation rows only."""
    for name in ('train', 'inner_fit', 'inner_stop', 'score'):
        if len(masks[name]) != len(data) or not np.asarray(masks[name], bool).any():
            raise ValueError(f'Empty or misaligned {name} rows')
    train, inner_fit, inner_stop, score = [np.asarray(masks[k], bool)
                                         for k in ('train', 'inner_fit', 'inner_stop', 'score')]
    if ((inner_fit | inner_stop) & ~train).any() or (inner_fit & inner_stop).any() or (train & score).any():
        raise ValueError('Fitting, internal stopping and scored rows are not isolated')
    source = ''.join(ast.dump(ast.parse(inspect.getsource(f)), include_attributes=False)
                     for f in (point_arrays, take_rows, train_inner_refit, point_fold))
    source += sha256(ROOT / 'src/dlnn/nets.py') + sha256(ROOT / 'src/dlnn/rain.py')
    context = {'identity': identity, 'family': family, 'lead': int(lead), 'architecture': architecture,
        'seed': int(seed), 'training': training, 'code_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'environment_sha256': sha256(reports / 'environment.json'),
        'sample_ids_sha256': hashlib.sha256('\n'.join(data.sample_id).encode()).hexdigest(),
        'masks': {k: hashlib.sha256(np.packbits(np.asarray(v, bool)).tobytes()).hexdigest() for k, v in masks.items()}}
    key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    cache = reports / 'fit_cache'
    cache.mkdir(parents=True, exist_ok=True)
    metadata_path, prediction_path = cache / f'{key}.json', cache / f'{key}.npz'
    if metadata_path.exists() and prediction_path.exists():
        saved = json.loads(metadata_path.read_text(encoding='utf-8'))
        if saved['context'] != context or sha256(prediction_path) != saved['prediction_sha256']:
            raise RuntimeError(f'Invalid verified fit cache: {key}')
        with np.load(prediction_path, allow_pickle=False) as arrays:
            prediction = arrays['prediction']
        if prediction.shape != (int(score.sum()),) or not np.isfinite(prediction).all():
            raise RuntimeError(f'Invalid prediction array in fit cache: {key}')
        return prediction, saved['fit'], key, True
    values = point_arrays(data, family, lead)
    arrays = values if isinstance(values, list) else [values]
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError('Nonfinite revised rain predictors')
    target = data.obs_mm.to_numpy('float32') - data[f'rain_lead{lead}'].to_numpy('float32')
    options = dict(architecture, learning_rate=training['learning_rate'], l2=training['l2'],
                   huber_delta=training['huber_delta'])
    if family == 'MLP':
        def build(x):
            return nets.build_mlp(x, **options)
    else:
        def build(x):
            return nets.build_rnn(x[0], x[1], **options)
    started = time.perf_counter()
    try:
        residual, fit = train_inner_refit(build, values, target, train, inner_fit, inner_stop, score,
                                          seed, training, nets.predict)
        prediction = np.maximum(0, data.loc[score, f'rain_lead{lead}'].to_numpy() + residual)
        if not np.isfinite(prediction).all():
            raise RuntimeError('Neural fit generated nonfinite validation predictions')
        fit.update(wall_seconds=time.perf_counter() - started, seed=int(seed),
                   train_rows=int(train.sum()), inner_fit_rows=int(inner_fit.sum()),
                   inner_stop_rows=int(inner_stop.sum()), validation_rows=int(score.sum()))
        temporary = cache / f'{key}.partial.npz'
        np.savez_compressed(temporary, prediction=prediction)
        os.replace(temporary, prediction_path)
        metadata_path.write_text(json.dumps({'context': context, 'fit': fit,
            'prediction_sha256': sha256(prediction_path)}, indent=2) + '\n', encoding='utf-8')
    except Exception:
        with (reports / 'fit_failures.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'recorded_utc': datetime.now(timezone.utc).isoformat(), 'fit_id': key,
                                     'context': context, 'traceback': traceback.format_exc()}) + '\n')
        raise
    return prediction, fit, key, False


def score_breakdown(frame, prediction='predicted'):
    """Agreed amount/class metrics on the same rows, including explicit dry/wet support."""
    rows = []
    for stratum, mask in [('overall', np.ones(len(frame), dtype=bool)),
                           ('dry', frame.observed.to_numpy() < 1), ('wet', frame.observed.to_numpy() >= 1)]:
        part = frame.loc[mask]
        support = len(part)
        part = part[np.isfinite(part.observed) & np.isfinite(part[prediction]) & np.isfinite(part.raw)]
        if not len(part):
            rows.append({'stratum': stratum, 'days': 0, 'MAE': np.nan, 'RMSE': np.nan,
                         'mean error (obs - fc)': np.nan, 'rainfall_ratio': np.nan,
                         'excluded_nonfinite_pairs': support, 'reason': 'no finite paired rows'})
            continue
        values = amount_scores(part.observed, part[prediction])
        raw = amount_scores(part.observed, part.raw)
        values.update(stratum=stratum, rainfall_ratio=float(part[prediction].sum() / part.observed.sum())
                      if part.observed.sum() else np.nan,
                      raw_MAE=raw['MAE'], raw_RMSE=raw['RMSE'],
                      relative_MAE=values['MAE'] / raw['MAE'] if raw['MAE'] else np.nan,
                      relative_RMSE=values['RMSE'] / raw['RMSE'] if raw['RMSE'] else np.nan)
        values['MAE_skill_percent'] = 100 * (1 - values['relative_MAE'])
        values['legacy_composite'] = .5 * (values['relative_MAE'] + values['relative_RMSE'])
        values.update(category_scores(rain_class(part.observed, 'daily'), rain_class(part[prediction], 'daily')))
        undefined = [key for key, value in values.items() if isinstance(value, (float, np.floating)) and np.isnan(value)]
        values['undefined_metrics'] = ', '.join(undefined)
        values['reason'] = 'zero denominator or absent event/class support for listed metrics' if undefined else ''
        values['excluded_nonfinite_pairs'] = support - len(part)
        rows.append(values)
    return pd.DataFrame(rows)


def select_a_predictions(predictions, counts, representation, config):
    """No test rows are accepted by this selection boundary."""
    if not predictions.partition.eq('validation').all():
        raise ValueError('Only validation predictions may enter selection')
    a = predictions[predictions.protocol.eq('A')]
    identifiers = sorted(a.config_id.unique())
    if len(identifiers) != 16:
        raise ValueError('All16 A candidates are required for selection')
    populations = [set(a.loc[a.config_id.eq(c), 'sample_id']) for c in identifiers]
    common = set.intersection(*populations)
    reference_dev_rows = max(map(len, populations))
    common_dates = a.loc[a.sample_id.isin(common), 'day'].nunique()
    sufficient = common_dates >= 100 and len(common) >= .5 * min(map(len, populations))
    rows, detailed = [], []
    for identifier in identifiers:
        part = a[a.config_id.eq(identifier)]
        if sufficient:
            part = part[part.sample_id.isin(common)]
        scores, wet_scores, fold_dispersion = [], [], []
        for (family, lead), group in part.groupby(['family', 'lead']):
            result = score_breakdown(group)
            result['config_id'], result['family'], result['lead'] = identifier, family, lead
            detailed.append(result)
            scores.append(result[result.stratum.eq('overall')].iloc[0])
            wet_scores.append(result[result.stratum.eq('wet')].iloc[0])
            fold_ratios = []
            for _, scored_fold in group.groupby('fold'):
                raw_mae = np.abs(scored_fold.observed - scored_fold.raw).mean()
                fold_ratios.append(np.abs(scored_fold.observed - scored_fold.predicted).mean() / raw_mae
                                   if raw_mae else np.nan)
            fold_dispersion.append(float(np.std(fold_ratios, ddof=1)))
        candidate = counts[counts.config_id.eq(identifier)]
        rep = representation[representation.config_id.eq(identifier) & representation.partition.eq('validation')]
        rows.append({'config_id': identifier, 'mean_relative_MAE': float(np.mean([s.relative_MAE for s in scores])),
            'legacy_composite': float(np.mean([s.legacy_composite for s in scores])), 'scored_rows_per_model': len(part) // 6,
            'mean_wet_relative_MAE': float(np.mean([s.relative_MAE for s in wet_scores])),
            'mean_wet_relative_RMSE': float(np.mean([s.relative_RMSE for s in wet_scores])),
            'mean_fold_relative_MAE_std': float(np.mean(fold_dispersion)),
            'common_dates': int(part.day.nunique()), 'gap_days': int(candidate.gap_days.iloc[0]),
            'block_days': int(candidate.block_days.iloc[0]),
            'fitting_row_loss': 1 - float(candidate.train_rows.mean() / reference_dev_rows),
            'representation_mean_absolute_deviation': float(rep.deviation_percentage_points.abs().mean())})
    table = pd.DataFrame(rows)
    best = table.mean_relative_MAE.min()
    ties = table[table.mean_relative_MAE <= best * (1 + config['protocol_a']['relative_tie_tolerance'])]
    winner = ties.sort_values(['fitting_row_loss', 'gap_days', 'representation_mean_absolute_deviation', 'config_id'],
                              ascending=[True, False, True, True], kind='stable').iloc[0]
    freeze = {'selected_A': winner.config_id, 'objective': 'mean validation MAE/rawMAE across2 architectures x leads1/3/7',
        'minimum_relative_MAE': float(best), 'selected_relative_MAE': float(winner.mean_relative_MAE),
        'practical_tie_tolerance': config['protocol_a']['relative_tie_tolerance'], 'practical_ties': list(ties.config_id),
        'matched_common_rows': len(common), 'matched_common_dates': int(common_dates), 'common_population_used': bool(sufficient),
        'fitting_row_loss_reference_population': reference_dev_rows,
        'common_population_rule': '>=100dates and >=50percent of smallest candidate OOF population, fixed pretraining',
        'controls': ['B_expanding', 'C_month'], 'holdout_scores_accessed': False,
        'tie_rule': 'lower fitting-row loss, stronger gap, lower representation deviation, stable configID',
        'wet_results': 'see screen_matched_metrics.csv; no wet deterioration is hidden',
        'negative_results': 'Candidate selection optimizes mean MAE; RMSE/wet/class skill may differ and remain reported.'}
    return table, pd.concat(detailed, ignore_index=True), freeze


@lru_cache(maxsize=1)
def screen_inputs(processed, reports):
    return (pd.read_csv(Path(processed) / 'rain_model.csv.gz', parse_dates=['day'], low_memory=False),
            pd.read_csv(Path(reports) / 'split_dates.csv.gz', parse_dates=['day']))


def run_screen_job(job):
    """One independent process owns its TensorFlow seed/state; no shared Keras thread state."""
    reports = Path(job['reports'])
    full, splits = screen_inputs(job['processed'], job['reports'])
    dates = splits[splits.config_id.eq(job['config_id']) & splits.fold.eq(job['fold'])]
    allowed = dates.loc[dates.outer_role.isin(['train', 'validation']), 'day']
    data = full[full.day.isin(allowed)].copy().reset_index(drop=True)
    labels = data[['day']].merge(dates[['day', 'outer_role', 'inner_role']], on='day', validate='many_to_one')
    masks = {'train': labels.outer_role.eq('train').to_numpy(),
        'inner_fit': labels.inner_role.eq('inner_fit').to_numpy(),
        'inner_stop': labels.inner_role.eq('inner_stop').to_numpy(),
        'score': labels.outer_role.eq('validation').to_numpy()}
    lead, family, fold = job['lead'], job['family'], job['fold']
    pred, fit, cache_id, reused = point_fold(data, masks, family, lead, job['architecture'],
        job['seed'], job['training'], reports, job['identity'])
    part = data.loc[masks['score'], ['sample_id', 'station_code', 'day', 'imputed_day', 'extreme',
                                    'quality_review', 'obs_mm', f'rain_lead{lead}']].copy()
    part = part.rename(columns={'obs_mm': 'observed', f'rain_lead{lead}': 'raw'})
    baselines = amount_baselines(data, lead, masks['train'], include_temperature=False, strict_missing=True)
    part['bias_corrected'] = baselines['A1 mean-bias correction (lead × season)'][masks['score']]
    part['linear'] = baselines['A2 linear regression on the residual'][masks['score']]
    part['predicted'] = pred
    part['config_id'], part['protocol'], part['family'] = job['config_id'], job['protocol'], family
    part['lead'], part['fold'] = lead, fold
    part['seed'], part['partition'] = job['seed'], 'validation'
    record = {k: job[k] for k in ('config_id', 'protocol', 'family', 'lead', 'fold')}
    record.update(cache_id=cache_id, reused=reused, **{k: v for k, v in fit.items() if k != 'history'})
    breakdowns = []
    for method in ('raw', 'bias_corrected', 'linear', 'predicted'):
        result = score_breakdown(part, method)
        for key in ('config_id', 'protocol', 'family', 'lead', 'fold'):
            result[key] = record[key]
        result['method'] = method
        breakdowns.append(result)
    return part, record, breakdowns


def screen_results(jobs, workers):
    if workers == 1:
        for job in jobs:
            yield run_screen_job(job)
        return
    if workers != 2:
        raise ValueError('This local resource check authorizes one or two fit processes')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        iterator = iter(jobs)
        pending = {pool.submit(run_screen_job, job) for job in islice(iterator, workers)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                yield future.result()
                job = next(iterator, None)
                if job is not None:
                    pending.add(pool.submit(run_screen_job, job))


def screen_stage(config, reports, processed):
    configure_cpu()
    feasibility = pd.read_csv(reports / 'candidate_feasibility.csv').fillna({'reason': ''})
    counts = pd.read_csv(reports / 'split_counts.csv')
    representation = pd.read_csv(reports / 'split_representation.csv')
    manifest = json.loads((reports / 'run_manifest.json').read_text(encoding='utf-8'))
    architectures = manifest['historical_screen_configs']
    identity = {'data_sha256': sha256(processed / 'rain_model.csv.gz'),
                'split_sha256': sha256(reports / 'split_dates.csv.gz')}
    predictions, fit_records, breakdowns = [], [], []
    total_fits = len(feasibility[feasibility.status.eq('feasible')]) * 5 * 2 * len(config['screening_leads'])
    jobs = []
    for candidate in feasibility.itertuples():
        if candidate.status != 'feasible':
            continue
        for family in ('MLP', 'SimpleRNN'):
            for lead in config['screening_leads']:
                for fold in range(5):
                    jobs.append({'config_id': candidate.config_id, 'protocol': candidate.protocol, 'family': family,
                        'lead': lead, 'fold': fold, 'seed': config['seed'] + fold, 'architecture': architectures[family],
                        'training': config['training'], 'identity': identity,
                        'reports': str(reports), 'processed': str(processed)})
    attempt = datetime.now(timezone.utc).isoformat()
    for completed, (part, record, scores) in enumerate(screen_results(jobs, config['compute']['workers']), start=1):
        predictions.append(part)
        fit_records.append(record)
        breakdowns.extend(scores)
        with (reports / 'screen_progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'attempt': attempt, 'completed': completed, 'total': total_fits, **record}) + '\n')
        print(f'S05 {completed}/{total_fits} {record["config_id"]} {record["family"]} '
              f'lead{record["lead"]} fold{record["fold"]}: epoch{record["best_epoch"]}, '
              f'{record["wall_seconds"]:.2f}s, cache={record["reused"]}', flush=True)
        if completed % 30 == 0:
            write_csv(pd.DataFrame(fit_records), reports / 'screen_fit_log.csv')
    oof = pd.concat(predictions, ignore_index=True)
    oof = oof.sort_values(['config_id', 'family', 'lead', 'sample_id']).reset_index(drop=True)
    expected = int(counts[counts.config_id.isin(feasibility.loc[feasibility.status.eq('feasible'), 'config_id'])]
                   .validation_rows.sum()) * 2 * len(config['screening_leads'])
    if len(oof) != expected or oof.duplicated(['config_id', 'family', 'lead', 'sample_id']).any():
        raise RuntimeError('OOF population does not match the frozen split manifest')
    if not np.isfinite(oof.predicted).all():
        raise RuntimeError('OOF keys duplicated or predictions nonfinite')
    write_csv(oof, processed / 'screen_oof.csv.gz')
    write_csv(pd.DataFrame(fit_records), reports / 'screen_fit_log.csv')
    write_csv(pd.concat(breakdowns, ignore_index=True), reports / 'screen_fold_metrics.csv')
    table, matched, freeze = select_a_predictions(oof, counts, representation, config)
    timing = pd.DataFrame(fit_records).groupby('config_id').agg(recorded_fit_seconds=('wall_seconds', 'sum'),
                                                             median_best_epoch=('best_epoch', 'median'))
    table = table.merge(timing, on='config_id', how='left', validate='one_to_one')
    write_csv(table, reports / 'A_screening.csv')
    write_csv(matched, reports / 'screen_matched_metrics.csv')
    controls = []
    for (identifier, family, lead), part in oof[oof.protocol.ne('A')].groupby(['config_id', 'family', 'lead']):
        score = score_breakdown(part)
        score['config_id'], score['family'], score['lead'] = identifier, family, lead
        controls.append(score)
    write_csv(pd.concat(controls, ignore_index=True), reports / 'control_screening.csv')
    freeze['fits'] = len(fit_records)
    freeze['fit_processes'] = config['compute']['workers']
    freeze['oof_predictions'] = len(oof)
    freeze['frozen_utc'] = datetime.now(timezone.utc).isoformat()
    (reports / 'A_selection.json').write_text(json.dumps(freeze, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(freeze), flush=True)
