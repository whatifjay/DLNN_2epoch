"""One-time test-year check, after the validation decision.

Final-fit policy of the submission: fit all development dates for the integer median of the five validation
best epochs (same protocol, family, inputs, seed and lead), seed 100*lead + 10000*s, then predict the held-out
rows once. Configurations: MLP rain-only, MLP + temperature, SimpleRNN rain-only; 5 seeds; A, B, C; leads 1-7.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import tempexp as T
from dlnn import nets
from dlnn.experiments import configure_cpu, take_rows
from dlnn.optional import frozen_inputs
from dlnn.training import build_point, fold_data

CONFIGS = [('MLP', 'rain'), ('MLP', 'temp'), ('SimpleRNN', 'rain')]


def final_fit(job):
    configure_cpu()
    import keras

    full, splits = frozen_inputs()
    data, masks = fold_data(full, splits, job['identifier'])
    family, lead, training = job['family'], job['lead'], job['training']
    raw = data[f'rain_lead{lead}']
    target = (data.obs_mm - raw).to_numpy('float32')
    values = T.arrays(data, family, lead, job['variant'])
    train, score = masks['train'], masks['score']
    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    model = build_point(take_rows(values, train), family, job['architecture'], training)
    history = model.fit(take_rows(values, train), target[train], epochs=job['epochs'],
                        batch_size=training['batch_size'], verbose=0)
    assert np.isfinite(history.history['loss']).all()
    prediction = np.maximum(0, raw[score].to_numpy() + nets.predict(model, take_rows(values, score)))
    return data.loc[score, ['sample_id', 'day', 'station_code', 'obs_mm']].rename(columns={'obs_mm': 'observed'}).assign(
        raw=raw[score].to_numpy(), predicted=prediction, protocol=job['protocol'], family=family,
        variant=job['variant'], seed_index=job['seed_index'], lead=lead, epochs=job['epochs'])


def main(output, workers):
    S = T.SUBMISSION
    config = json.loads((S / 'study.json').read_text(encoding='utf-8'))
    selection = json.loads((S / 'evidence/point_selection.json').read_text(encoding='utf-8'))
    ids = {'A': json.loads((S / 'evidence/A_selection.json').read_text(encoding='utf-8'))['selected_A'],
           'B': 'B_expanding', 'C': 'C_month'}
    val = pd.concat([pd.read_csv(f, usecols=['protocol', 'family', 'variant', 'seed_index', 'lead', 'fold', 'best_epoch'])
                     for f in sorted(output.glob('validation_*.csv.gz'))]).drop_duplicates()
    assert len(val) == 2100, f'expected 2,100 validation fits, found {len(val)}'
    epochs = val.groupby(['protocol', 'family', 'variant', 'seed_index', 'lead']).best_epoch.median().astype(int)

    # The submitted final epochs should equal the seed-0 rain-only medians reproduced here.
    frozen = {(r['protocol'], r['method'], r['lead']): r['epochs'] for r in selection['epochs']}
    mismatch = [(p, f, k) for p in ids for f in ('MLP', 'SimpleRNN') for k in T.LEADS
                if epochs[p, f, 'rain', 0, k] != frozen[p, 'MLP_huber' if f == 'MLP' else 'RNN', k]]
    print(f'Seed-0 rain-only epochs matching the submitted final epochs: {42 - len(mismatch)}/42 {mismatch or ""}', flush=True)

    jobs = [dict(identifier=ids[p], protocol=p, family=f, variant=v, seed_index=s, lead=k,
                 seed=100 * k + 10000 * s, epochs=int(epochs[p, f, v, s, k]),
                 architecture=selection['architectures'][p][f], training=config['training'])
            for p in ids for f, v in CONFIGS for s in T.SEEDS for k in T.LEADS]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = pd.concat(pool.map(final_fit, jobs, chunksize=2), ignore_index=True)
    result.to_csv(output / 'test_predictions.csv.gz', index=False)
    print(f'{len(jobs)} final fits in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)

    # Seed-0 rain-only predictions should reproduce the archived submitted test predictions.
    worst = 0.0
    for p in ids:
        for f in ('MLP', 'SimpleRNN'):
            for k in T.LEADS:
                with np.load(S / 'models' / p / f / f'lead{k}.npz') as archived:
                    mine = result[(result.protocol == p) & (result.family == f) & (result.variant == 'rain')
                                  & (result.seed_index == 0) & (result.lead == k)].predicted.to_numpy()
                    worst = max(worst, float(np.abs(mine - archived['prediction']).max()))
    print(f'Largest difference from the archived submitted test predictions (seed 0): {worst:.4f} mm/day', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]))
