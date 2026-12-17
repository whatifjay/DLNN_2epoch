"""Temperature-input and seed-stability experiment on the frozen AgroRain validation folds.

Reuses the submission's own code (final_submission/src/dlnn) read-only: same data, date masks, inner-stopping
probe, fresh refit, architectures and training settings. Only two things vary:
  * inputs:  'rain'  = the submitted inputs
             'temp'  = submitted inputs + temp_mean (lead-k forecast daily mean) + temp_range (max - mean)
  * seed:    base seed 100*lead + fold (the submission's OOF seed), plus 10000*s for s = 1..4
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SUBMISSION = Path(os.environ.get('AGRORAIN_SUBMISSION', Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(SUBMISSION / 'src'))

from dlnn import nets                                          # noqa: E402
from dlnn.experiments import configure_cpu, take_rows          # noqa: E402
from dlnn.optional import frozen_inputs                        # noqa: E402
from dlnn.rain import model_inputs, run_sequence, static_inputs  # noqa: E402
from dlnn.training import build_point, fold_data               # noqa: E402

PROTOCOLS = {'B': 'B_expanding', 'A': None, 'C': 'C_month'}    # A's id is read from evidence/A_selection.json
FAMILIES = ('MLP', 'SimpleRNN')
VARIANTS = ('rain', 'temp')
SEEDS = range(5)
LEADS = range(1, 8)
FOLDS = range(5)

DECISION_RULE = {
    'written_before_any_fit': True,
    'compared': "'temp' vs 'rain' inputs, same family, protocol, folds and seeds; predictions averaged over 5 seeds",
    'data': 'validation (out-of-fold) predictions only; no test rows are fitted, predicted or scored in this stage',
    'keep_temperature_if_all': [
        'MAE lower beyond chance at >= 1 lead (95% calendar-week block interval of the paired difference below 0)',
        'no lead worse beyond chance (no week interval entirely above 0)',
        'mean MAE over leads 1-7 lower, and mean RMSE over leads 1-7 not higher',
    ],
    'applied_separately_to': 'each protocol (A, B, C) and family (MLP, SimpleRNN); protocol B is the reported one',
    'seed_stability': 'MAE per seed (pooled over folds); report mean, std and range over the 5 seeds, and in how '
                      'many seeds the MLP beats the SimpleRNN at each lead (rain-only inputs)',
}


def temperature(data, lead):
    mean = data[f'temp_lead{lead}_mean']
    return pd.DataFrame({'temp_mean': mean, 'temp_range': data[f'temp_lead{lead}_max'] - mean}, index=data.index)


def arrays(data, family, lead, variant):
    extra = [temperature(data, lead)] if variant == 'temp' else []
    if family == 'MLP':
        return pd.concat([model_inputs(data, lead), *extra], axis=1).to_numpy('float32')
    return [run_sequence(data, lead).astype('float32'),
            pd.concat([static_inputs(data, lead), *extra], axis=1).to_numpy('float32')]


def fit(job):
    """The submission's validation_fit (non-screen path) with the input variant and seed as parameters."""
    configure_cpu()
    import keras

    full, splits = frozen_inputs()
    data, masks = fold_data(full, splits, job['identifier'], job['fold'])
    family, lead, training = job['family'], job['lead'], job['training']
    raw = data[f'rain_lead{lead}']
    target = (data.obs_mm - raw).to_numpy('float32')
    values = arrays(data, family, lead, job['variant'])
    assert np.isfinite(take_rows(values, masks['train'])[0] if family == 'SimpleRNN' else values[masks['train']]).all()

    def build(mask):
        return build_point(take_rows(values, mask), family, job['architecture'], training)

    start = time.perf_counter()
    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    probe = build(masks['inner_fit'])
    best = nets.fit_early_stopping(
        probe, take_rows(values, masks['inner_fit']), target[masks['inner_fit']],
        take_rows(values, masks['inner_stop']), target[masks['inner_stop']],
        max_epochs=training['max_epochs'], patience=training['patience'], batch_size=training['batch_size'])
    del probe
    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    refit = build(masks['train'])
    history = refit.fit(take_rows(values, masks['train']), target[masks['train']], epochs=best,
                        batch_size=training['batch_size'], verbose=0)
    assert np.isfinite(history.history['loss']).all()
    score = masks['score']
    prediction = np.maximum(0, raw[score].to_numpy() + nets.predict(refit, take_rows(values, score)))
    return data.loc[score, ['sample_id', 'day', 'station_code', 'obs_mm']].rename(columns={'obs_mm': 'observed'}).assign(
        raw=raw[score].to_numpy(), predicted=prediction, protocol=job['protocol'], family=family,
        variant=job['variant'], seed_index=job['seed_index'], seed=job['seed'], lead=lead, fold=job['fold'],
        best_epoch=best, seconds=time.perf_counter() - start)


def main(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'decision_rule.json').write_text(json.dumps(
        dict(DECISION_RULE, written_at=time.strftime('%Y-%m-%d %H:%M:%S %Z')), indent=2), encoding='utf-8')
    config = json.loads((SUBMISSION / 'study.json').read_text(encoding='utf-8'))
    selection = json.loads((SUBMISSION / 'evidence/point_selection.json').read_text(encoding='utf-8'))
    PROTOCOLS['A'] = json.loads((SUBMISSION / 'evidence/A_selection.json').read_text(encoding='utf-8'))['selected_A']
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for protocol, identifier in PROTOCOLS.items():
            t0 = time.perf_counter()
            jobs = [dict(identifier=identifier, protocol=protocol, family=family, variant=variant,
                         architecture=selection['architectures'][protocol][family], training=config['training'],
                         lead=lead, fold=fold, seed_index=s, seed=100 * lead + fold + 10000 * s)
                    for family in FAMILIES for variant in VARIANTS for s in SEEDS for lead in LEADS for fold in FOLDS]
            assert not selection['extreme_policy'][protocol]['exclude_extremes']
            result = pd.concat(pool.map(fit, jobs, chunksize=4), ignore_index=True)
            result.to_csv(output / f'validation_{protocol}.csv.gz', index=False)
            print(f'{protocol}: {len(jobs)} fits in {(time.perf_counter() - t0) / 60:.1f} min '
                  f'(total {(time.perf_counter() - started) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]))
