"""S06: original grids, validation-only decisions, then seven-lead point models.

The S05 fit functions stay unchanged so their 540 verified caches remain valid.
"""
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from itertools import islice, product

import numpy as np
import pandas as pd

from dlnn import nets
from dlnn.bootstrap import DayBootstrap, interval
from dlnn.experiments import (
    configure_cpu,
    point_arrays,
    run_screen_job,
    score_breakdown,
    screen_inputs,
    take_rows,
)
from dlnn.features import rain_class
from dlnn.paths import ROOT
from dlnn.rain import (
    THRESHOLDS,
    amount_baselines,
    category_scores,
    classes_from_exceedance,
    fit_logistic,
    forecast_features,
    linear_residual,
    matching_cutoff,
    model_inputs,
    predict_logistic,
    run_sequence,
    season,
    static_inputs,
)
from dlnn.revision import sha256, write_csv


def atomic_json(path, value):
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def selected_protocols(reports):
    a = json.loads((reports / 'A_selection.json').read_text(encoding='utf-8'))
    if a['holdout_scores_accessed']:
        raise RuntimeError('A screening must remain validation-only')
    return {'A': a['selected_A'], 'B': 'B_expanding', 'C': 'C_month'}


def s06_controls(config):
    defaults = dict(profile='full', tuning='original_grid', point_repeats=config['training']['point_repeats'],
                    final_members=config['training']['final_members'], comparison_models=True)
    supplied = config.get('s06', {})
    if set(supplied) - set(defaults):
        raise ValueError(f'Unknown S06 controls: {set(supplied) - set(defaults)}')
    controls = dict(defaults, **supplied)
    if controls['profile'] not in ('full', 'proof_of_concept'):
        raise ValueError('S06 profile must be full or proof_of_concept')
    if controls['tuning'] not in ('original_grid', 'screened'):
        raise ValueError('S06 tuning must be original_grid or screened')
    if any(type(controls[k]) is not int or not 1 <= controls[k] <= 5 for k in ('point_repeats', 'final_members')):
        raise ValueError('S06 repeat/member controls must be integers from1 to5')
    if type(controls['comparison_models']) is not bool:
        raise ValueError('S06 comparison_models must be boolean')
    if controls['profile'] == 'full' and controls != defaults:
        raise ValueError('Reduced S06 budgets require profile=proof_of_concept; full acceptance keeps the approved budget')
    return controls


def s06_outputs(config, reports, processed):
    if s06_controls(config)['profile'] == 'proof_of_concept':
        return reports / 'proof_of_concept', processed / 'proof_of_concept'
    return reports, processed


def s06_marker(config):
    return 'S06_proof_of_concept.json' if s06_controls(config)['profile'] == 'proof_of_concept' else 'S06_verified.json'


def original_grids():
    return {
        'MLP': [dict(loss=loss, units=u, layers=n, dropout=d)
                for loss, u, n, d in product(('mse', 'huber'), (32, 64, 128), (1, 2, 3), (0., .2))],
        'SimpleRNN': [dict(loss='huber', units=u, dense=h, dropout=d)
                      for u, h, d in product((16, 32, 64), (0, 32), (0., .2))],
    }


def common_identity(reports, processed):
    return {'data_sha256': sha256(processed / 'rain_model.csv.gz'),
            'split_sha256': sha256(reports / 'split_dates.csv.gz')}


def tuning_jobs(config, reports, processed):
    identity = common_identity(reports, processed)
    grids = original_grids()
    if s06_controls(config)['tuning'] == 'screened':
        screened = json.loads((reports / 'run_manifest.json').read_text(encoding='utf-8'))['historical_screen_configs']
        grids = {family: [architecture] for family, architecture in screened.items()}
    return [dict(config_id=identifier, protocol=protocol, family=family, architecture=architecture,
                 grid_id=f'{family}_{number:02}', lead=lead, fold=fold, seed=config['seed'] + fold,
                 training=config['training'], identity=identity, reports=str(reports), processed=str(processed),
                 phase='tuning')
            for protocol, identifier in selected_protocols(reports).items()
            for family, grid in grids.items() for number, architecture in enumerate(grid)
            for lead in config['screening_leads'] for fold in range(5)]


def fold_data(job, final=False):
    full, splits = screen_inputs(str(ROOT / job['processed']), str(ROOT / job['reports']))
    dates = splits[splits.config_id.eq(job['config_id'])]
    if final:
        development = dates.loc[dates.outer_role.isin(['train', 'validation']), 'day'].unique()
        test = dates.loc[dates.outer_role.eq('test'), 'day'].unique()
        if set(development) & set(test):
            raise RuntimeError('Development/test date overlap')
        data = full[full.day.isin(np.concatenate([development, test]))].copy().reset_index(drop=True)
        masks = {'train': data.day.isin(development).to_numpy(), 'score': data.day.isin(test).to_numpy()}
    else:
        dates = dates[dates.fold.eq(job['fold'])]
        allowed = dates.loc[dates.outer_role.isin(['train', 'validation']), 'day']
        data = full[full.day.isin(allowed)].copy().reset_index(drop=True)
        roles = data[['day']].merge(dates[['day', 'outer_role', 'inner_role']], on='day', validate='many_to_one')
        masks = {'train': roles.outer_role.eq('train').to_numpy(),
                 'inner_fit': roles.inner_role.eq('inner_fit').to_numpy(),
                 'inner_stop': roles.inner_role.eq('inner_stop').to_numpy(),
                 'score': roles.outer_role.eq('validation').to_numpy()}
    if job.get('exclude_extremes', False):
        ordinary = data.obs_mm.to_numpy() < job['cutoff']
        masks['train'] = masks['train'] & ordinary
        if not final:
            masks['inner_fit'] = masks['inner_fit'] & ordinary
            # Stopping rows are unchanged; they are never gradient-fitting rows.
    validate_masks(data, masks)
    return data, masks


def validate_masks(data, masks):
    for name, mask in masks.items():
        if len(mask) != len(data) or np.asarray(mask).dtype != bool or not np.any(mask):
            raise ValueError(f'Empty/misaligned {name}')
    if (masks['train'] & masks['score']).any():
        raise ValueError('Training and scored rows overlap')
    if 'inner_fit' in masks:
        if ((masks['inner_fit'] & ~masks['train']).any()
                or (masks['inner_fit'] & masks['inner_stop']).any()
                or (masks['inner_stop'] & masks['score']).any()):
            raise ValueError('Internal epoch selection is not isolated')
    for left, right in [('train', 'score'), ('inner_fit', 'inner_stop'), ('inner_stop', 'score')]:
        if left in masks and right in masks:
            if set(data.loc[masks[left], 'day']) & set(data.loc[masks[right], 'day']):
                raise ValueError('Dates must be assigned together')


def arrays_for(data, family, lead):
    if family == 'SimpleRNN_detail':
        return [run_sequence(data, lead, detail=True, include_temperature=False, strict_missing=True).astype('float32'),
                static_inputs(data, lead, include_temperature=False, strict_missing=True).to_numpy('float32')]
    return point_arrays(data, family, lead)


def build_point(values, family, architecture, training):
    options = dict(architecture, learning_rate=training['learning_rate'], l2=training['l2'],
                   huber_delta=training['huber_delta'])
    if family == 'MLP':
        return nets.build_mlp(values, **options)
    return nets.build_rnn(values[0], values[1], **options)


def prediction_frame(data, mask, job, prediction):
    part = data.loc[mask, ['sample_id', 'station_code', 'day', 'obs_mm', f'rain_lead{job["lead"]}',
                           'imputed_day', 'extreme', 'quality_review', 'telemetry', 'rain_stratum']].copy()
    part = part.rename(columns={'obs_mm': 'observed', f'rain_lead{job["lead"]}': 'raw'})
    for key in ('config_id', 'protocol', 'lead', 'family', 'seed', 'fold'):
        part[key] = job[key]
    part['partition'] = 'test' if job['phase'] == 'final' else 'validation'
    part['method'], part['repeat'] = job.get('method', 'MLP'), job.get('repeat', 0)
    part['excluded_training_extremes'] = job.get('exclude_extremes', False)
    part['predicted'] = prediction
    return part.reset_index(drop=True)


def cached_point(job, data, masks):
    """Selected OOF probe/refit or fixed-epoch full-development refit, committed atomically per fit."""
    configure_cpu()
    reports = ROOT / job['reports']
    validate_masks(data, masks)
    final = job['phase'] == 'final'
    if final:
        selection_path = ROOT / job.get('selection_path', str(reports / 'point_selection.json'))
        freeze = json.loads(selection_path.read_text(encoding='utf-8'))
        if freeze['holdout_scores_accessed'] or sha256(selection_path) != job['freeze_sha256']:
            raise RuntimeError('Final inference requires the unchanged pre-test freeze')
    # Freeze validation authorizes inference; only actual fitting/inference inputs identify reusable models.
    context = {k: v for k, v in job.items() if k not in ('reports', 'processed', 'selection_path', 'freeze_sha256')}
    context.update(code_sha256=sha256(ROOT / 'src/dlnn/training.py'),
                   fit_code_sha256=sha256(ROOT / 'src/dlnn/experiments.py'),
                   nets_sha256=sha256(ROOT / 'src/dlnn/nets.py'), rain_sha256=sha256(ROOT / 'src/dlnn/rain.py'),
                   environment_sha256=sha256(reports / 'environment.json'),
                   sample_ids_sha256=hashlib.sha256('\n'.join(data.sample_id).encode()).hexdigest(),
                   masks={k: hashlib.sha256(np.packbits(v).tobytes()).hexdigest() for k, v in masks.items()})
    key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    cache = reports / 'fit_cache'
    cache.mkdir(parents=True, exist_ok=True)
    meta_path, out_path = cache / f'{key}.json', cache / f'{key}.npz'
    weights = cache / f'{key}.weights.h5'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if (meta['context'] != context or not out_path.is_file() or sha256(out_path) != meta['prediction_sha256']
                or (job.get('save_weights') and (not weights.is_file() or sha256(weights) != meta['weights_sha256']))):
            raise RuntimeError(f'Invalid S06 cache: {key}; preserve and inspect, never silently replace')
        with np.load(out_path, allow_pickle=False) as z:
            output = {k: z[k] for k in z.files}
        if (output['prediction'].shape != (int(masks['score'].sum()),)
                or not all(np.isfinite(v).all() for v in output.values())):
            raise RuntimeError(f'Invalid S06 cached arrays: {key}')
        return output, meta['fit'], key, True
    import keras
    started = time.perf_counter()
    try:
        values = arrays_for(data, job['family'], job['lead'])
        if not all(np.isfinite(x).all() for x in (values if isinstance(values, list) else [values])):
            raise ValueError('Nonfinite predictors')
        target = (data.obs_mm - data[f'rain_lead{job["lead"]}']).to_numpy('float32')
        output, fit = {}, {}
        training = job['training']
        keras.backend.clear_session()
        nets.set_seed(job['seed'])
        if final:
            best = job['epochs']
        else:
            probe = build_point(take_rows(values, masks['inner_fit']), job['family'], job['architecture'], training)
            start = time.perf_counter()
            best, history = nets.fit_early_stopping(probe, take_rows(values, masks['inner_fit']), target[masks['inner_fit']],
                take_rows(values, masks['inner_stop']), target[masks['inner_stop']], max_epochs=training['max_epochs'],
                patience=training['patience'], batch_size=training['batch_size'], return_history=True)
            if not all(np.isfinite(history[k]).all() for k in ('loss', 'val_loss')):
                raise RuntimeError('Nonfinite internal epoch-selection loss')
            # Leakage-safe S07 dressing data: probe has never fitted the internal stopping rows.
            output['calibration_prediction'] = np.maximum(0, data.loc[masks['inner_stop'], f'rain_lead{job["lead"]}']
                                                           + nets.predict(probe, take_rows(values, masks['inner_stop'])))
            fit.update(history=history, epochs_run=len(history['loss']), probe_seconds=time.perf_counter() - start)
            del probe
            keras.backend.clear_session()
            nets.set_seed(job['seed'])
        model = build_point(take_rows(values, masks['train']), job['family'], job['architecture'], training)
        start = time.perf_counter()
        history = model.fit(take_rows(values, masks['train']), target[masks['train']], epochs=best,
                            batch_size=training['batch_size'], verbose=0)
        if not np.isfinite(history.history['loss']).all():
            raise RuntimeError('Nonfinite training loss')
        fit['refit_seconds'] = time.perf_counter() - start
        start = time.perf_counter()
        output['residual'] = nets.predict(model, take_rows(values, masks['score']))
        output['prediction'] = np.maximum(0, data.loc[masks['score'], f'rain_lead{job["lead"]}'].to_numpy()
                                           + output['residual'])
        if not all(np.isfinite(v).all() for v in output.values()):
            raise RuntimeError('Nonfinite neural output')
        fit.update(inference_seconds=time.perf_counter() - start, best_epoch=int(best),
                   trainable_parameters=int(sum(np.prod(v.shape) for v in model.trainable_weights)),
                   **{k + '_rows': int(v.sum()) for k, v in masks.items()})
        if job.get('save_weights'):
            temporary = cache / f'{key}.partial.weights.h5'
            model.save_weights(temporary)
            os.replace(temporary, weights)
        temporary = cache / f'{key}.partial.npz'
        np.savez_compressed(temporary, **output)
        os.replace(temporary, out_path)
        fit['wall_seconds'] = time.perf_counter() - started
        meta = {'context': context, 'fit': fit, 'prediction_sha256': sha256(out_path)}
        if final:
            meta['creation_selection_freeze_sha256'] = job['freeze_sha256']
        if job.get('save_weights'):
            meta['weights_sha256'] = sha256(weights)
        atomic_json(meta_path, meta)  # metadata last: interrupted partial fits are never called verified
        del model
        keras.backend.clear_session()
        return output, fit, key, False
    except BaseException:
        with (reports / 'fit_failures.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'recorded_utc': stamp(), 'fit_id': key, 'context': context,
                                     'traceback': traceback.format_exc()}) + '\n')
        raise


def validation_summary(part, cutoff):
    result = {}
    observed, prediction, raw = (part[k].to_numpy() for k in ('observed', 'predicted', 'raw'))
    for name, mask in [('overall', np.ones(len(part), bool)), ('ordinary', observed < cutoff),
                       ('wet', observed >= 1), ('extreme', observed >= cutoff)]:
        for label, error in [('absolute_error', np.abs(observed - prediction)),
                             ('squared_error', (observed - prediction) ** 2),
                             ('raw_absolute_error', np.abs(observed - raw)),
                             ('raw_squared_error', (observed - raw) ** 2)]:
            result[f'{name}_{label}'] = float(error[mask].sum())
        result[f'{name}_rows'] = int(mask.sum())
    return result


def run_point_job(job):
    if job['phase'] == 'tuning':
        part, record, _ = run_screen_job(job)
        record.update(grid_id=job['grid_id'], architecture=json.dumps(job['architecture'], sort_keys=True),
                      phase='tuning', **validation_summary(part, job['cutoff']))
        return None, record, None
    final = job['phase'] == 'final'
    data, masks = fold_data(job, final)
    output, fit, key, reused = cached_point(job, data, masks)
    part = prediction_frame(data, masks['score'], job, output['prediction'])
    record = {k: job.get(k) for k in ('phase', 'config_id', 'protocol', 'family', 'method', 'lead', 'fold', 'seed', 'repeat')}
    record.update(cache_id=key, reused=reused, exclude_extremes=job['exclude_extremes'],
                  architecture=json.dumps(job['architecture'], sort_keys=True),
                  **{k: v for k, v in fit.items() if k != 'history'})
    if not final:
        record.update(validation_summary(part, job['cutoff']))
    if final:
        part['residual'] = output['residual']
        record['selection_freeze_sha256'] = job['freeze_sha256']
    calibration = None
    if not final and job['phase'] == 'oof' and job['method'].startswith('MLP_') and job['repeat'] == 0:
        calibration = prediction_frame(data, masks['inner_stop'], job, output['calibration_prediction'])
        calibration['partition'] = 'internal_stopping'
        calibration['cache_id'] = key
    return part, record, calibration


def byte_lock(stream, offset, length=1, release=False):
    stream.seek(offset)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, length)
    else:
        import fcntl
        fcntl.lockf(stream, fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB, length, offset)


def runner_lock(reports, worker=False):
    """OS byte locks survive stale files; worker slots also prevent restart after a parent-only hard kill."""
    path = reports / 'runner.lock'
    with path.open('ab') as stream:
        if path.stat().st_size < 3:
            stream.write(b'000')
    stream = path.open('r+b')
    if worker:
        for offset in (1, 2):
            try:
                byte_lock(stream, offset)
                return stream
            except OSError:
                continue
    else:
        try:
            for offset in (0, 1, 2):
                byte_lock(stream, offset)  # rejects an active parent or any surviving old worker
            for offset in (1, 2):
                byte_lock(stream, offset, release=True)
            return stream  # parent retains byte0 until every owned worker exits
        except OSError:
            pass
    stream.close()
    raise RuntimeError('A runner or training worker still owns this run. Inspect processes; do not delete the lock file.')


def worker_guard(reports):
    from pathlib import Path
    global _worker_guard, _worker_log
    _worker_guard = runner_lock(Path(reports), worker=True)
    _worker_log = (Path(reports) / f'S06_worker_{os.getpid()}.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = _worker_log


def job_results(jobs, workers):
    if workers == 1:
        for job in jobs:
            yield run_point_job(job)
        return
    if workers != 2:
        raise ValueError('Hardware contract permits one or two CPU workers')
    pool = ProcessPoolExecutor(max_workers=workers, initializer=worker_guard,
                               initargs=(str(ROOT / jobs[0]['reports']),))
    try:
        iterator = iter(jobs)
        pending = {pool.submit(run_point_job, job) for job in islice(iterator, workers)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                yield future.result()
                job = next(iterator, None)
                if job is not None:
                    pending.add(pool.submit(run_point_job, job))
    finally:
        # Windows terminal Ctrl+C reaches workers too. Wait for owned workers before releasing the runner lock.
        pool.shutdown(wait=True, cancel_futures=True)


def collect_jobs(jobs, config, reports, records, frames=None, calibration=None, ensembles=None):
    attempt = stamp()
    for completed, (part, record, cal) in enumerate(job_results(jobs, config['compute']['workers']), 1):
        records.append(record)
        event = dict(attempt=attempt, recorded_utc=stamp(), completed=completed, total=len(jobs), **record)
        with (reports / 'point_progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event) + '\n')
        print(f'S06 {record["phase"]} {completed}/{len(jobs)} {record["config_id"]} '
              f'{record["family"]} lead{record["lead"]} fold/member{record["fold"]} '
              f'epoch{record["best_epoch"]} cache={record["reused"]}', flush=True)
        if frames is not None and part is not None:
            frames.append(part)
        if calibration is not None and cal is not None:
            calibration.append(cal)
        if ensembles is not None:
            key = tuple(record[k] for k in ('config_id', 'protocol', 'method', 'lead', 'repeat'))
            if key not in ensembles:
                ensembles[key] = [part.drop(columns='residual').copy(), np.zeros(len(part)), []]
            base, residual, seeds = ensembles[key]
            if base.sample_id.tolist() != part.sample_id.tolist():
                raise RuntimeError('Ensemble member keys differ')
            residual += part.residual.to_numpy()
            seeds.append(record['seed'])
        if completed % 30 == 0:
            write_csv(pd.DataFrame(records), reports / 'point_fit_log.partial.csv')


def aggregate_validation(records, keys):
    table = pd.DataFrame(records)
    if ('phase' in table and table.phase.eq('final').any()) or (
            'partition' in table and not table.partition.eq('validation').all()):
        raise ValueError('Only validation records may enter selection')
    order = [k for k in ('protocol', 'family', 'grid_id', 'lead', 'exclude_extremes', 'fold', 'seed') if k in table]
    table = table.sort_values(order, kind='stable')  # stable sums/freezes despite worker completion order
    sums = [c for c in table if c.endswith(('_error', '_rows')) and c.startswith(('overall_', 'ordinary_', 'wet_', 'extreme_'))]
    result = table.groupby(keys, dropna=False)[sums].sum().reset_index()
    for name in ('overall', 'ordinary', 'wet', 'extreme'):
        n = result[f'{name}_rows'].replace(0, np.nan)
        result[f'{name}_MAE'] = result[f'{name}_absolute_error'] / n
        result[f'{name}_RMSE'] = np.sqrt(result[f'{name}_squared_error'] / n)
        result[f'{name}_relative_MAE'] = (result[f'{name}_absolute_error']
                                         / result[f'{name}_raw_absolute_error'].replace(0, np.nan))
        result[f'{name}_relative_RMSE'] = np.sqrt(result[f'{name}_squared_error']
                                                               / result[f'{name}_raw_squared_error'].replace(0, np.nan))
    result['legacy_composite'] = .5 * (result.overall_relative_MAE + result.overall_relative_RMSE)
    metrics = [k for k in result if k.endswith(('MAE', 'RMSE')) or k == 'legacy_composite']
    result['undefined_metrics'] = result[metrics].apply(lambda row: ', '.join(row.index[row.isna()]), axis=1)
    result['reason'] = np.where(result.undefined_metrics.str.len() > 0,
                                'no eligible stratum rows or zero raw-error denominator for listed metrics', '')
    return result


def choose_architectures(tuning):
    if not tuning.partition.eq('validation').all():
        raise ValueError('Only validation records may select architectures')
    result = {}
    for protocol, part in tuning.groupby('protocol'):
        result[protocol] = {}
        for family, group in part.groupby('family'):
            summary = group.groupby(['grid_id', 'architecture']).overall_relative_MAE.mean().reset_index()
            winner = summary.sort_values(['overall_relative_MAE', 'grid_id'], kind='stable').iloc[0]
            result[protocol][family] = json.loads(winner.architecture)
    return result


def choose_extreme_policy(sensitivity):
    """Conservative, declared before tests: require ordinary gain without full/wet deterioration."""
    if not sensitivity.partition.eq('validation').all():
        raise ValueError('Only validation records may select the extreme policy')
    policies = {}
    for protocol, part in sensitivity.groupby('protocol'):
        columns = [f'{s}_relative_{m}' for s, m in
                   [('ordinary', 'MAE'), ('overall', 'MAE'), ('wet', 'MAE'), ('wet', 'RMSE')]]
        mean = part.groupby('exclude_extremes')[columns].mean()
        keep, omit = mean.loc[False], mean.loc[True]
        supported = bool(np.isfinite(mean.to_numpy()).all()
                         and omit.ordinary_relative_MAE < .99 * keep.ordinary_relative_MAE
                         and omit.overall_relative_MAE <= keep.overall_relative_MAE
                         and omit.wet_relative_MAE <= keep.wet_relative_MAE
                         and omit.wet_relative_RMSE <= keep.wet_relative_RMSE)
        policies[protocol] = {'exclude_extremes': supported,
                             'reason': 'ordinary MAE gain >1percent and no overall/wet MAE or wet RMSE loss'
                             if supported else 'retain all training targets: exclusion lacks the required validation support',
                             'extreme_validation_rows_per_lead': int(part[~part.exclude_extremes].extreme_rows.max()),
                             'limitation': 'extreme support is sparse; no claim of general extreme-event safety'}
    return policies


def method_definitions(chosen, comparisons=True):
    methods = {
        'A5': ('MLP', dict(layers=0, dropout=0., loss='mse')),
        'A4': ('MLP', dict(layers=0, dropout=0., loss='huber')),
        'MLP_mse': ('MLP', dict(chosen['MLP'], loss='mse')),
        'MLP_huber': ('MLP', dict(chosen['MLP'], loss='huber')),
        'RNN': ('SimpleRNN', chosen['SimpleRNN']),
        'RNN_detail': ('SimpleRNN_detail', chosen['SimpleRNN']),
    }
    return methods if comparisons else {key: methods[key] for key in ('MLP_' + chosen['MLP']['loss'], 'RNN')}


def selected_jobs(config, reports, processed, selection, phase, epochs=None, output_reports=None):
    jobs = []
    controls = s06_controls(config)
    output_reports = reports if output_reports is None else output_reports
    identity = common_identity(reports, processed)
    report_path = reports.relative_to(ROOT) if reports.is_relative_to(ROOT) else reports
    processed_path = processed.relative_to(ROOT) if processed.is_relative_to(ROOT) else processed
    for protocol, identifier in selected_protocols(reports).items():
        chosen = selection['architectures'][protocol]
        main_mlp = 'MLP_' + chosen['MLP']['loss']
        for method, (family, architecture) in method_definitions(chosen, controls['comparison_models']).items():
            for lead in config['leads']:
                repeats = range(controls['point_repeats']) if method in (main_mlp, 'RNN') \
                    and lead in config['screening_leads'] else range(1)
                for repeat in repeats:
                    for fold in range(controls['final_members'] if phase == 'final' else 5):
                        job = dict(config_id=identifier, protocol=protocol, family=family, architecture=architecture,
                            method=method, lead=lead, fold=fold, seed=100 * lead + 1000 * repeat + fold,
                            repeat=repeat, phase=phase, training=config['training'],
                            exclude_extremes=selection['extreme_policy'][protocol]['exclude_extremes'],
                            cutoff=config['extreme_cutoff_mm'], identity=identity,
                            reports=str(report_path), processed=str(processed_path))
                        if phase == 'final':
                            job.update(epochs=epochs[(protocol, method, lead)],
                                       freeze_sha256=sha256(output_reports / 'point_selection.json'),
                                       selection_path=str(output_reports / 'point_selection.json'),
                                       save_weights=method in (main_mlp, 'RNN') and repeat == 0)
                        jobs.append(job)
    return jobs


def freeze_json(path, content):
    """Never update a selection freeze after test inference, including on restart."""
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved != content:
            raise RuntimeError(f'Frozen decisions differ: {path.name}; inspect before proceeding')
    else:
        atomic_json(path, content)
        with (path.parent / 'point_freeze_events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'recorded_utc': stamp(), 'freeze': path.name, 'sha256': sha256(path)}) + '\n')


def reference_predictions(config, reports, processed):
    """Original statistical references, trained on the relevant fold/full development only."""
    amounts, classes = [], []
    for protocol, identifier in selected_protocols(reports).items():
        for lead in config['leads']:
            for fold in range(6):
                final = fold == 5
                job = dict(config_id=identifier, protocol=protocol, lead=lead, fold=-1 if final else fold,
                           family='statistical', seed=config['seed'], phase='final' if final else 'oof',
                           reports=str(reports), processed=str(processed))
                data, masks = fold_data(job, final)
                train, score = masks['train'], masks['score']
                observed = data.obs_mm.to_numpy()
                raw = data[f'rain_lead{lead}'].to_numpy()
                pred = amount_baselines(data, lead, train, include_temperature=False, strict_missing=True)
                if not all(np.isfinite(v[score]).all() for v in pred.values()):
                    raise RuntimeError('A statistical reference lacks fitting support; inspect the fold')
                x = model_inputs(data, lead, include_temperature=False, strict_missing=True)
                pred['A3 linear regression, MLP inputs'] = np.maximum(0, raw + linear_residual(x, observed - raw, train))
                # Original lookup reference (not a new model): amount bins x regional terciles, train-only.
                region = data[f'rain_lead{lead}_region'].to_numpy()
                cell = np.searchsorted([0, .3, 1, 2, 4, 7, 12, 20, 35], raw, side='left') * 3 \
                    + np.searchsorted(np.quantile(region[train], [1/3, 2/3]), region, side='right')
                medians = pd.Series(observed[train]).groupby(cell[train]).median()
                pred['lookup_median'] = pd.Series(cell).map(medians).fillna(np.median(observed[train])).to_numpy()
                pred['T0 always 0 mm'] = np.zeros(len(data))
                for method, prediction in pred.items():
                    frame = prediction_frame(data, score, dict(job, method=method), prediction[score])
                    amounts.append(frame)
                x = forecast_features(data, lead, include_temperature=False, strict_missing=True)
                z = ((x - x[train].mean()) / x[train].std().replace(0, 1)).to_numpy()
                probabilities, raw_cuts, prob_cuts = [], [], []
                for threshold in THRESHOLDS.values():
                    event = (observed >= threshold).astype(float)
                    prob = predict_logistic(fit_logistic(z[train], event[train]), z)
                    probabilities.append(prob)
                    raw_cuts.append(matching_cutoff(raw[train], event[train].mean()))
                    prob_cuts.append(matching_cutoff(prob[train], event[train].mean()))
                predictions = {'R0 always dry': np.full(len(data), 'dry'),
                               'R1 raw forecast': np.asarray(rain_class(raw, 'daily').astype(str)),
                               'R2 raw frequency-matched': classes_from_exceedance([raw] * 3, raw_cuts),
                               'R3 logistic frequency-matched': classes_from_exceedance(probabilities, prob_cuts)}
                for method, prediction in predictions.items():
                    frame = prediction_frame(data, score, dict(job, method=method), raw[score])
                    frame = frame.drop(columns='predicted')
                    frame['predicted_class'] = prediction[score]
                    for j, threshold in enumerate(THRESHOLDS.values()):
                        frame[f'prob_ge{threshold:g}'] = probabilities[j][score] if method.startswith('R3') else np.nan
                        frame[f'climate_ge{threshold:g}'] = float((observed[train] >= threshold).mean())
                    classes.append(frame)
    return pd.concat(amounts, ignore_index=True), pd.concat(classes, ignore_index=True)


def add_derived_predictions(frame, selection):
    frames = [frame]
    for protocol, part in frame.groupby('protocol'):
        main = 'MLP_' + selection['architectures'][protocol]['MLP']['loss']
        alias = part[part.method.eq(main)].copy()
        alias['method'] = 'MLP'
        frames.append(alias)
        for source, name in [(main, 'MLP + keep zero'), ('A4', 'A4 + keep zero')]:
            alias = part[part.method.eq(source)].copy()
            alias['method'] = name
            alias.loc[alias.raw.eq(0), 'predicted'] = 0.
            frames.append(alias)
    return pd.concat(frames, ignore_index=True)


def point_metrics(frame):
    rows = []
    for key, part in frame.groupby(['protocol', 'config_id', 'partition', 'method', 'lead', 'repeat']):
        score = score_breakdown(part)
        for name, mask in [('light', part.observed.between(1, 10, inclusive='left')),
                           ('heavy', part.observed.between(10, 20, inclusive='left')),
                           ('very_heavy', (part.observed >= 20) & ~part.extreme), ('extreme', part.extreme),
                           ('observed_only', ~part.imputed_day), ('imputed', part.imputed_day)]:
            extra = score_breakdown(part.loc[mask]).iloc[[0]].copy()
            extra['stratum'] = name
            score = pd.concat([score, extra], ignore_index=True)
        for name, value in zip(['protocol', 'config_id', 'partition', 'method', 'lead', 'repeat'], key):
            score[name] = value
        rows.append(score)
    return pd.concat(rows, ignore_index=True)


def check_prediction_keys(frame, config, reports, processed):
    full, splits = screen_inputs(str(processed), str(reports))
    for (identifier, partition, method, lead, repeat), part in frame.groupby(
            ['config_id', 'partition', 'method', 'lead', 'repeat']):
        dates = splits[splits.config_id.eq(identifier)]
        expected = set(full.loc[full.day.isin(dates.loc[dates.outer_role.eq(partition), 'day']), 'sample_id'])
        if set(part.sample_id) != expected or part.sample_id.duplicated().any():
            raise RuntimeError(f'Unexpected prediction population: {identifier}/{partition}/{method}/{lead}/{repeat}')
        if not np.isfinite(part.predicted).all() or (part.predicted < 0).any():
            raise RuntimeError('Nonfinite/negative point predictions')
    for identifier in selected_protocols(reports).values():
        for partition in ('validation', 'test'):
            part = frame[frame.config_id.eq(identifier) & frame.partition.eq(partition)]
            required = ('MLP', 'RNN', 'RNN_detail', 'A4', 'A5', 'MLP_mse', 'MLP_huber') \
                if s06_controls(config)['comparison_models'] else ('MLP', 'RNN')
            for method in required:
                if set(part.loc[part.method.eq(method) & part.repeat.eq(0), 'lead']) != set(config['leads']):
                    raise RuntimeError('Missing required family/lead')


def point_diagnostics(point, reports):
    comparisons = [('MLP', 'A2 linear regression on the residual'), ('MLP', 'A3 linear regression, MLP inputs'),
                   ('A5', 'A3 linear regression, MLP inputs'), ('A4', 'A5'), ('MLP_huber', 'MLP_mse'),
                   ('MLP_mse', 'A5'), ('MLP_huber', 'A4'), ('A4 + keep zero', 'MLP'), ('MLP + keep zero', 'MLP'),
                   ('RNN', 'MLP'), ('RNN_detail', 'MLP')]
    rows = []
    for (protocol, partition, lead), part in point[point.repeat.eq(0)].groupby(['protocol', 'partition', 'lead']):
        pivot = part.pivot(index='sample_id', columns='method', values='predicted')
        base = part.drop_duplicates('sample_id').set_index('sample_id').loc[pivot.index]
        observed = base.observed.to_numpy()
        boots = {name: DayBootstrap(base.day, block_days=days) for name, days in [('days', 1), ('weeks', 7)]}
        for left, right in comparisons:
            if left not in pivot or right not in pivot:
                rows.append(dict(protocol=protocol, partition=partition, lead=lead, left=left, right=right,
                                 reason='comparison deferred by proof-of-concept controls'))
                continue
            difference = np.abs(observed - pivot[left].to_numpy()) - np.abs(observed - pivot[right].to_numpy())
            row = dict(protocol=protocol, partition=partition, lead=lead, left=left, right=right,
                       rows=len(base), dates=int(base.day.nunique()))
            for name, bootstrap in boots.items():
                mean, draws = bootstrap.mean(difference)
                low, high = interval(draws)
                row.update(difference=float(mean), **{f'low_{name}': float(low), f'high_{name}': float(high)})
            rows.append(row)
    write_csv(pd.DataFrame(rows), reports / 'point_comparisons.csv')
    slices = []
    methods = ['A0 raw forecast', 'A2 linear regression on the residual', 'A4', 'MLP', 'RNN', 'RNN_detail']
    for (protocol, partition, method, lead), part in point[point.repeat.eq(0) & point.method.isin(methods)].groupby(
            ['protocol', 'partition', 'method', 'lead']):
        for dimension, labels in [('season', season(part.day)), ('station', part.station_code),
                                   ('telemetry', part.telemetry)]:
            for category in sorted(set(labels)):
                score = score_breakdown(part[np.asarray(labels) == category])
                score['protocol'], score['partition'], score['method'], score['lead'] = protocol, partition, method, lead
                score['dimension'], score['category'] = dimension, category
                slices.append(score)
    write_csv(pd.concat(slices, ignore_index=True), reports / 'point_slices.csv')


def cache_inventory(reports, records):
    inventory = {}
    for key in sorted({record['cache_id'] for record in records}):
        metadata = reports / 'fit_cache' / f'{key}.json'
        meta = json.loads(metadata.read_text(encoding='utf-8'))
        paths = [metadata, metadata.with_suffix('.npz')]
        if 'weights_sha256' in meta:
            paths.append(metadata.with_suffix('.weights.h5'))
        for path in paths:
            inventory[path.relative_to(reports).as_posix()] = sha256(path)
    return inventory


def train_stage(config, reports, processed):
    configure_cpu()
    controls = s06_controls(config)
    out_reports, out_processed = s06_outputs(config, reports, processed)
    out_reports.mkdir(parents=True, exist_ok=True)
    out_processed.mkdir(parents=True, exist_ok=True)
    if not json.loads((reports / 'S05_ACCEPTANCE.json').read_text(encoding='utf-8'))['status'] == 'accepted':
        raise RuntimeError('Finish S05 acceptance before S06')
    records = []
    jobs = tuning_jobs(config, reports, processed)
    for job in jobs:
        job['cutoff'] = config['extreme_cutoff_mm']
    collect_jobs(jobs, config, out_reports, records)
    tuning = aggregate_validation(records, ['protocol', 'config_id', 'family', 'grid_id', 'architecture', 'lead'])
    tuning['partition'] = 'validation'
    write_csv(tuning, out_reports / 'point_tuning.csv')
    architectures = choose_architectures(tuning)
    tuning_freeze = dict(architectures=architectures, tuning_mode=controls['tuning'],
                         objective='mean pooled validation MAE/rawMAE over leads1/3/7',
                         tuning_sha256=sha256(out_reports / 'point_tuning.csv'), holdout_scores_accessed=False)
    freeze_json(out_reports / 'point_architectures.json', tuning_freeze)
    sensitivity_records, sensitivity_frames = [], []
    for protocol, identifier in selected_protocols(reports).items():
        chosen = architectures[protocol]['MLP']
        keep = [r for r in records if r['protocol'] == protocol and r['family'] == 'MLP'
                and json.loads(r['architecture']) == chosen]
        sensitivity_records.extend([dict(r, exclude_extremes=False) for r in keep])
        for record in keep:
            job = dict(record, phase='sensitivity', method='MLP', reports=str(reports), processed=str(processed))
            data, masks = fold_data(job)
            with np.load(reports / 'fit_cache' / f'{record["cache_id"]}.npz', allow_pickle=False) as z:
                sensitivity_frames.append(prediction_frame(data, masks['score'], job, z['prediction']))
        sensitivity_jobs = [dict(config_id=identifier, protocol=protocol, family='MLP', architecture=chosen,
            method='MLP', phase='sensitivity', lead=lead, fold=fold, seed=config['seed'] + fold,
            training=config['training'], exclude_extremes=True, cutoff=config['extreme_cutoff_mm'],
            identity=common_identity(reports, processed), reports=str(reports), processed=str(processed))
            for lead in config['screening_leads'] for fold in range(5)]
        collect_jobs(sensitivity_jobs, config, out_reports, sensitivity_records, sensitivity_frames)
    sensitivity = aggregate_validation(sensitivity_records, ['protocol', 'exclude_extremes', 'lead'])
    sensitivity['partition'] = 'validation'
    write_csv(sensitivity, out_reports / 'extreme_sensitivity.csv')
    sensitivity_oof = pd.concat(sensitivity_frames, ignore_index=True).sort_values(
        ['protocol', 'excluded_training_extremes', 'lead', 'sample_id'])
    write_csv(sensitivity_oof, out_processed / 'extreme_sensitivity_oof.csv.gz')
    selection = dict(tuning_freeze, extreme_policy=choose_extreme_policy(sensitivity),
                     sensitivity_sha256=sha256(out_reports / 'extreme_sensitivity.csv'),
                     selection_rule='ordinary relativeMAE improves >1percent; no overall/wet MAE or wet RMSE increase',
                     cutoff=config['extreme_cutoff_mm'], final_members=controls['final_members'],
                     execution_controls=controls, full_scientific_budget_completed=controls['profile'] == 'full',
                     final_epoch_rule='floor of median base-repeat inner best epochs for each method/lead; at least1')
    freeze_json(out_reports / 'point_policy.json', selection)
    records.extend([r for r in sensitivity_records if r.get('phase') == 'sensitivity'])
    oof, calibration = [], []
    oof_jobs = selected_jobs(config, reports, processed, selection, 'oof')
    collect_jobs(oof_jobs, config, out_reports, records, oof, calibration)
    selected_records = pd.DataFrame([r for r in records if r['phase'] == 'oof' and r['repeat'] == 0])
    epochs = {key: max(1, int(group.best_epoch.median())) for key, group in
              selected_records.groupby(['protocol', 'method', 'lead'])}
    epoch_rows = [dict(protocol=k[0], method=k[1], lead=int(k[2]), epochs=v) for k, v in sorted(epochs.items())]
    selection['epochs'] = epoch_rows
    selection['oof_fit_cache_ids'] = sorted(r['cache_id'] for r in records if r['phase'] == 'oof')
    freeze_json(out_reports / 'point_selection.json', selection)  # no holdout inference above this line
    ensembles = {}
    collect_jobs(selected_jobs(config, reports, processed, selection, 'final', epochs, out_reports), config, out_reports,
                 records, ensembles=ensembles)
    tests = []
    for base, residual, seeds in ensembles.values():
        if len(seeds) != controls['final_members'] or len(set(seeds)) != len(seeds):
            raise RuntimeError('Incomplete final ensemble')
        base['predicted'] = np.maximum(0, base.raw.to_numpy() + residual / len(seeds))
        base['member_seeds'], base['seed'], base['fold'] = json.dumps(sorted(seeds)), -1, -1
        tests.append(base)
    point = add_derived_predictions(pd.concat(oof + tests, ignore_index=True), selection)
    references, classes = reference_predictions(config, reports, processed)
    point = pd.concat([point, references], ignore_index=True)
    point = point.sort_values(['config_id', 'partition', 'method', 'lead', 'repeat', 'sample_id']).reset_index(drop=True)
    check_prediction_keys(point, config, reports, processed)
    write_csv(point[point.partition.eq('validation')], out_processed / 'point_oof.csv.gz')
    write_csv(point[point.partition.eq('test')], out_processed / 'point_test.csv.gz')
    cal = pd.concat(calibration, ignore_index=True).sort_values(['config_id', 'method', 'lead', 'fold', 'sample_id'])
    write_csv(cal, out_processed / 'point_calibration.csv.gz')
    write_csv(classes, out_processed / 'class_predictions.csv.gz')
    scores = point_metrics(point)
    write_csv(scores[scores.partition.eq('validation')], out_reports / 'point_validation_scores.csv')
    write_csv(scores[scores.partition.eq('test')], out_reports / 'point_test_scores.csv')
    class_scores = []
    for key, part in classes.groupby(['protocol', 'config_id', 'partition', 'method', 'lead']):
        row = dict(zip(['protocol', 'config_id', 'partition', 'method', 'lead'], key))
        row.update(category_scores(rain_class(part.observed, 'daily'), part.predicted_class))
        if key[3].startswith('R3'):
            for threshold in THRESHOLDS.values():
                observed = (part.observed >= threshold).to_numpy()
                denominator = np.mean((part[f'climate_ge{threshold:g}'] - observed) ** 2)
                row[f'BSS_ge{threshold:g}'] = 1 - np.mean((part[f'prob_ge{threshold:g}'] - observed) ** 2) / denominator \
                    if denominator else np.nan
        undefined = [k for k, v in row.items() if isinstance(v, (float, np.floating)) and np.isnan(v)]
        row['undefined_metrics'] = ', '.join(undefined)
        row['reason'] = 'zero denominator or absent event/class support for listed metrics' if undefined else ''
        class_scores.append(row)
    write_csv(pd.DataFrame(class_scores), out_reports / 'class_scores.csv')
    reliability = []
    for (protocol, partition, lead), part in classes[classes.method.str.startswith('R3')].groupby(
            ['protocol', 'partition', 'lead']):
        for threshold in THRESHOLDS.values():
            probabilities = part[f'prob_ge{threshold:g}'].to_numpy()
            for number in range(10):
                mask = (probabilities >= number / 10) & ((probabilities < (number + 1) / 10)
                                                        if number < 9 else probabilities <= 1)
                reliability.append(dict(protocol=protocol, partition=partition, lead=lead, threshold=threshold,
                    bin=number, rows=int(mask.sum()),
                    mean_probability=float(probabilities[mask].mean()) if mask.any() else np.nan,
                    observed_frequency=float((part.loc[mask, 'observed'] >= threshold).mean()) if mask.any() else np.nan,
                    reason='' if mask.any() else 'empty probability bin'))
    write_csv(pd.DataFrame(reliability), out_reports / 'class_reliability.csv')
    write_csv(pd.DataFrame(records), out_reports / 'point_fit_log.csv')
    atomic_json(out_reports / 'point_cache_manifest.json', cache_inventory(reports, records))
    coverage = point[point.repeat.eq(0)].groupby(['protocol', 'partition', 'method', 'lead']).agg(
        rows=('sample_id', 'size'), dates=('day', 'nunique')).reset_index()
    write_csv(coverage, out_reports / 'point_prediction_coverage.csv')
    point_diagnostics(point, out_reports)
    atomic_json(out_reports / 'point_execution.json', dict(completed_utc=stamp(),
        profile=controls['profile'], full_scientific_budget_completed=controls['profile'] == 'full',
        fit_records=len(records), oof_rows=int(point.partition.eq('validation').sum()),
        test_rows=int(point.partition.eq('test').sum()), pre_test_freeze_sha256=sha256(out_reports / 'point_selection.json'),
        expected_oof_gaps='B warm-up and A embargo dates remain absent; coverage checked against frozen masks',
        holdout_scored_only_after_freeze=True))


def fit_budget(config, reports, processed):
    """Exact nominal jobs; tuning cache reuse is counted by verified S05-compatible architecture records."""
    controls = s06_controls(config)
    if controls['profile'] == 'proof_of_concept':
        historical = json.loads((reports / 'run_manifest.json').read_text(encoding='utf-8'))['historical_screen_configs']
        selection = dict(architectures={protocol: historical for protocol in selected_protocols(reports)},
                         extreme_policy={protocol: {'exclude_extremes': False} for protocol in selected_protocols(reports)})
        outer = len(selected_jobs(config, reports, processed, selection, 'oof'))
        final = outer // 5 * controls['final_members']
        sensitivity = len(selected_protocols(reports)) * len(config['screening_leads']) * 5
        tuning_total, tuning_new = len(tuning_jobs(config, reports, processed)), 0
        if controls['tuning'] == 'original_grid':
            full = fit_budget(dict(config, s06={'profile': 'full'}), reports, processed)
            tuning_new = tuning_total - sum(full['tuning_reused_S05'].values()) \
                - sum(full['representative_tuning_caches'].values())
        return dict(profile='proof_of_concept', controls=controls, tuning_jobs=tuning_total, tuning_reused_S05=90,
                    sensitivity_new_outer_fits=sensitivity, selected_OOF_outer_fits=outer,
                    final_fixed_epoch_fits=final, outstanding_neural_jobs=tuning_new + outer + final + sensitivity,
                    outstanding_model_fit_calls=2 * (tuning_new + outer + sensitivity) + final,
                    note='Initial proof-of-concept budget. Compatible selected-fit caches reduce actual work on restart. '
                         'Full scientific acceptance and deferred experiments remain pending.')
    jobs = tuning_jobs(config, reports, processed)
    identity = common_identity(reports, processed)
    log = pd.read_csv(reports / 'screen_fit_log.csv')
    historical = json.loads((reports / 'run_manifest.json').read_text(encoding='utf-8'))['historical_screen_configs']
    reused = {family: int(log[log.config_id.isin(selected_protocols(reports).values()) & log.family.eq(family)].shape[0])
              for family in original_grids()}
    cached = {'MLP': 0, 'SimpleRNN': 0}
    for path in (reports / 'fit_cache').glob('*.json'):
        meta = json.loads(path.read_text(encoding='utf-8'))
        context = meta['context']
        if (context.get('identity') == identity
                and context.get('training') == config['training'] and 'phase' not in context
                and context.get('architecture') != historical.get(context.get('family'))):
            # Exact matching to tuning jobs is checked by point_fold before reuse; these are representative pilots.
            if any(context['family'] == j['family'] and context['lead'] == j['lead']
                   and context['seed'] == j['seed'] and context['architecture'] == j['architecture'] for j in jobs):
                cached[context['family']] += 1
    return dict(tuning_total={'MLP': 1620, 'SimpleRNN': 540}, tuning_reused_S05=reused,
                representative_tuning_caches=cached, sensitivity_new_outer_fits=45,
                selected_OOF_outer_fits={'linear_MSE': 105, 'linear_Huber': 105,
                                        'MLP_mse_and_huber': 390, 'RNN': 285, 'RNN_detail': 105},
                final_fixed_epoch_fits={'linear_MSE': 105, 'linear_Huber': 105,
                                       'MLP_mse_and_huber': 390, 'RNN': 285, 'RNN_detail': 105},
                outstanding_neural_jobs=4095 - sum(cached.values()),
                outstanding_model_fit_calls=7200 - 2 * sum(cached.values()),
                note='Each outer fit = internal epoch probe + fresh refit; each final member = one fixed-epoch fit. '
                     'Extra main-point repeats use5 seeds at leads1/3/7; repeat0 is reused. '
                     'Statistical fits and derived keep-zero predictions are additional inexpensive work.')
