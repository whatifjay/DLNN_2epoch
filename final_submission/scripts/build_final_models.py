"""Build the temperature + wind final models and their evidence from the completed input experiments.

Inputs: the submitted data, the wind forecast archive in data/open_meteo/forecast_wind, and the combined
temperature + wind validation run (scripts/wind_seeds/combexp.py), whose 5-seed out-of-fold predictions and best
epochs become the archived validation predictions and frozen epochs.

Usage, from the final_submission folder:
  python scripts/build_final_models.py outputs/wind_seeds/combined outputs/temperature_seeds outputs/wind_seeds/experiment 5
"""
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from dlnn import nets                                                          # noqa: E402
from dlnn.experiments import configure_cpu, point_arrays, take_rows            # noqa: E402
from dlnn.paths import EVIDENCE, PROCESSED                                     # noqa: E402
from dlnn.revision import sha256, write_csv                                    # noqa: E402
from dlnn.training import _hash_rows, build_point, fit_member, fold_data, member_seed  # noqa: E402
from dlnn.weather import EXTRA_INPUTS, attach_wind, build_wind_table           # noqa: E402

WIND_DIR = ROOT / 'data/open_meteo/forecast_wind/ecmwf_ifs025'
MEMBERS = 5
FAMILIES = ('MLP', 'SimpleRNN')
LEADS = range(1, 8)


@lru_cache(maxsize=1)
def inputs():
    data = pd.read_csv(PROCESSED / 'rain_model.csv.gz', parse_dates=['day'], low_memory=False)
    wind = pd.read_csv(PROCESSED / 'wind_daily.csv.gz', parse_dates=['day'])
    splits = pd.read_csv(PROCESSED / 'split_dates.csv.gz', parse_dates=['day'])
    return attach_wind(data, wind), splits


def fit_final(job):
    """One final member: fit all development rows for its frozen epochs, save weights, predict held-out rows."""
    configure_cpu()
    data, splits = inputs()
    part, masks = fold_data(data, splits, job['identifier'])
    values = point_arrays(part, job['family'], job['lead'], weather=True)
    start = time.perf_counter()
    model = fit_member(part, masks, job['family'], job['lead'], job['architecture'], job['training'],
                       job['seed'], job['epochs'], values)
    fit_seconds = time.perf_counter() - start
    path = ROOT / 'models' / job['protocol'] / job['family'] / job['weights']
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(path)
    start = time.perf_counter()
    residual = nets.predict(model, take_rows(values, masks['score']))
    inference = time.perf_counter() - start
    return dict(job, residual=residual, fit_seconds=fit_seconds, inference_seconds=inference,
                trainable_parameters=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
                train_rows=int(masks['train'].sum()), score_rows=int(masks['score'].sum()))


def probe(job):
    """Lead-1 validation fold, member 0: timed inner-stopping probe with history, timed refit and inference."""
    configure_cpu()
    import keras
    data, splits = inputs()
    part, masks = fold_data(data, splits, job['identifier'], job['fold'])
    family, lead, training = job['family'], job['lead'], job['training']
    values = point_arrays(part, family, lead, weather=True)
    target = (part.obs_mm - part[f'rain_lead{lead}']).to_numpy('float32')
    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    t0 = time.perf_counter()
    model = build_point(take_rows(values, masks['inner_fit']), family, job['architecture'], training)
    best, history = nets.fit_early_stopping(
        model, take_rows(values, masks['inner_fit']), target[masks['inner_fit']],
        take_rows(values, masks['inner_stop']), target[masks['inner_stop']], max_epochs=training['max_epochs'],
        patience=training['patience'], batch_size=training['batch_size'], return_history=True)
    probe_seconds = time.perf_counter() - t0
    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    t0 = time.perf_counter()
    refit = build_point(take_rows(values, masks['train']), family, job['architecture'], training)
    refit.fit(take_rows(values, masks['train']), target[masks['train']], epochs=best,
              batch_size=training['batch_size'], verbose=0)
    refit_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    nets.predict(refit, take_rows(values, masks['score']))
    inference = time.perf_counter() - t0
    return dict(protocol=job['protocol'], method=family, lead=lead, fold=job['fold'],
                trainable_parameters=sum(int(np.prod(w.shape)) for w in refit.trainable_weights),
                refit_seconds=refit_seconds, probe_seconds=probe_seconds, inference_seconds=inference,
                score_rows=float(masks['score'].sum()), best_epoch=best, history=history)


def main(combined, temperature, wind_run, workers):
    config = json.loads((ROOT / 'study.json').read_text(encoding='utf-8'))
    selection = json.loads((EVIDENCE / 'point_selection.json').read_text(encoding='utf-8'))
    ids = {'A': json.loads((EVIDENCE / 'A_selection.json').read_text(encoding='utf-8'))['selected_A'],
           'B': 'B_expanding', 'C': 'C_month'}

    # 1. Wind table, identical to the one used by the experiments.
    model_table = pd.read_csv(PROCESSED / 'rain_model.csv.gz', parse_dates=['day'], low_memory=False)
    wind = build_wind_table(WIND_DIR, model_table)
    lead_cols = [c for c in wind if c.startswith('wind_lead') and not c.startswith('wind_lead0')]
    assert wind[lead_cols].notna().all().all(), 'Wind inputs must be complete on every model row'
    experiment_wind = pd.read_csv(ROOT / 'outputs/wind_seeds/wind_daily.csv', parse_dates=['day'])
    pd.testing.assert_frame_equal(wind.reset_index(drop=True), experiment_wind[wind.columns].reset_index(drop=True))
    write_csv(wind, PROCESSED / 'wind_daily.csv.gz')
    print(f'wind_daily.csv.gz: {len(wind):,} rows, identical to the experiment table', flush=True)

    # 2. Archived out-of-fold validation predictions: mean of the five seeds' floored amounts.
    cols = ['protocol', 'fold', 'lead', 'sample_id', 'family', 'seed_index', 'predicted', 'best_epoch', 'seed']
    val = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted(combined.glob('validation_*.csv.gz'))])
    assert val.groupby(['protocol', 'family', 'seed_index', 'lead', 'fold']).ngroups == 1050
    oof = val.groupby(['protocol', 'fold', 'lead', 'sample_id', 'family']).predicted.mean().unstack('family').reset_index()
    old = PROCESSED / 'validation_predictions.csv.gz'
    rain_only = PROCESSED / 'validation_predictions_rain_only.csv.gz'
    if not rain_only.exists():
        shutil.copyfile(old, rain_only)
    previous = pd.read_csv(rain_only)
    key = ['protocol', 'fold', 'lead', 'sample_id']
    assert previous[key].sort_values(key).reset_index(drop=True).equals(oof[key].sort_values(key).reset_index(drop=True))
    oof = oof.set_index(key).loc[pd.MultiIndex.from_frame(previous[key])].reset_index()[key + ['MLP', 'SimpleRNN']]
    write_csv(oof, old)

    # 3. Frozen epochs: per member, the integer median of its five fold best epochs.
    fold_epochs = val.drop_duplicates(['protocol', 'family', 'seed_index', 'lead', 'fold']).rename(
        columns={'family': 'architecture', 'seed_index': 'member'})
    fold_epochs = fold_epochs[['protocol', 'architecture', 'member', 'lead', 'fold', 'seed', 'best_epoch']].sort_values(
        ['protocol', 'architecture', 'member', 'lead', 'fold'])
    write_csv(fold_epochs, EVIDENCE / 'selected_fold_epochs.csv')
    medians = fold_epochs.groupby(['protocol', 'architecture', 'member', 'lead']).best_epoch.median().astype(int)
    epochs = {p: {f: {str(k): [int(medians[p, f, m, k]) for m in range(MEMBERS)] for k in LEADS} for f in FAMILIES}
              for p in ids}

    # 4. Final members: 3 protocols x 2 families x 7 leads x 5 members.
    for p in ids:
        for f in FAMILIES:
            for old_file in (ROOT / 'models' / p / f).glob('lead*'):
                old_file.unlink()
    jobs = [dict(identifier=ids[p], protocol=p, family=f, lead=k, member=m, seed=member_seed(k, m),
                 epochs=epochs[p][f][str(k)][m], weights=f'lead{k}_m{m}.weights.h5',
                 architecture=selection['architectures'][p][f], training=config['training'])
            for p in ids for f in FAMILIES for k in LEADS for m in range(MEMBERS)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fitted = list(pool.map(fit_final, jobs, chunksize=2))
        print(f'{len(fitted)} final members in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)
        probes = list(pool.map(probe, [dict(identifier=ids[p], protocol=p, family=f, lead=1, fold=fold, seed=member_seed(1, 0) + fold,
                                            architecture=selection['architectures'][p][f], training=config['training'])
                                       for p in ids for f in FAMILIES for fold in range(5)]))

    data, splits = inputs()
    identity = {name: sha256(PROCESSED / name) for name in ('rain_model.csv.gz', 'wind_daily.csv.gz', 'split_dates.csv.gz')}
    test_rows = []
    for p in ids:
        part, masks = fold_data(data, splits, ids[p])
        keys, hashes = _hash_rows(part, {'train': masks['train'], 'score': masks['score']})
        score = masks['score']
        for f in FAMILIES:
            for k in LEADS:
                members = sorted([r for r in fitted if (r['protocol'], r['family'], r['lead']) == (p, f, k)],
                                 key=lambda r: r['member'])
                residuals = np.stack([r['residual'] for r in members])
                raw = part.loc[score, f'rain_lead{k}'].to_numpy()
                prediction = np.maximum(0, raw + residuals).mean(axis=0)
                stem = ROOT / 'models' / p / f / f'lead{k}'
                np.savez(stem.with_suffix('.npz'), residuals=residuals, prediction=prediction)
                meta = {'context': {
                    'config_id': ids[p], 'protocol': p, 'family': f, 'lead': k, 'phase': 'final',
                    'inputs': ['submitted rain features'] + EXTRA_INPUTS, 'architecture': selection['architectures'][p][f],
                    'training': config['training'], 'identity': identity, 'sample_ids_sha256': keys, 'masks': hashes,
                    'members': [{'member': r['member'], 'seed': r['seed'], 'epochs': r['epochs'], 'weights': r['weights'],
                                 'weights_sha256': sha256(stem.parent / r['weights'])} for r in members]},
                    'fit': {'trainable_parameters': members[0]['trainable_parameters'], 'train_rows': members[0]['train_rows'],
                            'score_rows': members[0]['score_rows'], 'fit_seconds': [round(r['fit_seconds'], 3) for r in members],
                            'inference_seconds': [round(r['inference_seconds'], 4) for r in members]},
                    'prediction_sha256': sha256(stem.with_suffix('.npz'))}
                stem.with_suffix('.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
                test_rows.append(pd.DataFrame({'protocol': p, 'family': f, 'lead': k,
                                               'sample_id': part.loc[score, 'sample_id'].to_numpy(), 'ensemble': prediction}))

    # 5. The MLP ensembles must reproduce the combined experiment's test-year predictions.
    test = pd.concat(test_rows)
    experiment = pd.read_csv(combined / 'test_predictions.csv.gz').groupby(['protocol', 'lead', 'sample_id']).predicted.mean()
    mlp = test[test.family.eq('MLP')].set_index(['protocol', 'lead', 'sample_id']).ensemble
    gap = float((mlp - experiment.reindex(mlp.index)).abs().max())
    print(f'MLP ensembles vs combined-experiment test predictions: max difference {gap:.2e} mm/day', flush=True)
    assert gap < 1e-4

    # 6. Learning curves and fit cost from the timed lead-1 probes.
    curves = []
    for r in probes:
        if r['fold'] == 0:
            curves.append(pd.DataFrame({'protocol': r['protocol'], 'architecture': r['method'], 'lead': 1, 'fold': 0,
                                        'epoch': np.arange(1, len(r['history']['loss']) + 1),
                                        'inner_fit_loss': r['history']['loss'], 'inner_stop_loss': r['history']['val_loss'],
                                        'best_epoch': r['best_epoch']}))
    write_csv(pd.concat(curves), EVIDENCE / 'learning_curves.csv')
    old_cost = pd.read_csv(EVIDENCE / 'fit_cost.csv')
    cost = pd.concat([old_cost[old_cost.method.eq('Linear')],
                      pd.DataFrame([{k: v for k, v in r.items() if k != 'history'} for r in probes])], ignore_index=True)
    write_csv(cost[old_cost.columns].sort_values(['protocol', 'method', 'fold']), EVIDENCE / 'fit_cost.csv')

    # 7. Frozen final-model record and the input-selection evidence.
    final = {
        'inputs': ['submitted rain features'] + EXTRA_INPUTS, 'members': MEMBERS,
        'seeds_by_member': [f'100 x lead + {10000 * m}' for m in range(MEMBERS)],
        'architectures': selection['architectures'], 'epochs': epochs,
        'epoch_rule': 'integer median of the five validation-fold best epochs of the same member',
        'ensemble_rule': 'mean of the five members\' corrected amounts, each floored at 0 mm/day',
        'input_selection': {
            'candidates': ['rain only (submitted features)', '+ temperature', '+ wind', '+ temperature + wind'],
            'rule': 'scripts/temperature_seeds/README.md; written before each experiment\'s first fit',
            'outcome': 'temperature + wind ranked first on 5-seed validation MAE in A, B and C for the MLP; the strict '
                       'rule passed only in C (B: RMSE +0.0065 mm/day). Adopted for both networks by team decision.',
            'holdout_scores_accessed_before_adoption': True},
        'architecture_and_split_selection': 'rain-only inputs (evidence/point_selection.json, evidence/A_selection.json)',
    }
    (EVIDENCE / 'final_models.json').write_text(json.dumps(final, indent=1), encoding='utf-8')

    rows = []
    sources = [('rain only', temperature, 'rain', 'temperature_decision.csv', 'MAE_rain'),
               ('+ temperature', temperature, 'temp', 'temperature_decision.csv', 'MAE_temp'),
               ('+ wind', wind_run, 'wind', 'wind_decision.csv', 'MAE_wind'),
               ('+ temperature + wind', combined, 'wind', 'wind_decision.csv', 'MAE_wind')]
    for label, folder, _, file, column in sources:
        decision = pd.read_csv(folder / file)
        for _, d in decision.iterrows():
            rows.append(dict(protocol=d.protocol, family=d.family, inputs=label,
                             validation_MAE=d[f'mean_{column}'],
                             validation_MAE_change=0.0 if label == 'rain only' else d.mean_MAE_diff,
                             validation_RMSE_change=0.0 if label == 'rain only' else d.mean_RMSE_diff,
                             leads_better=0 if label == 'rain only' else d.better_leads,
                             leads_worse=0 if label == 'rain only' else d.worse_leads,
                             rule='' if label == 'rain only' else
                             'keep' if d.decision.startswith('KEEP') else 'do not keep'))
    write_csv(pd.DataFrame(rows), EVIDENCE / 'input_selection.csv')
    print('Evidence written.', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
