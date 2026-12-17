"""Combined temperature + wind inputs: the same design as the temperature and wind experiments.

Inputs added to the submitted ones: temp_mean, temp_range (scripts/temperature_seeds) and wind_mean, wind_range
(scripts/wind_seeds). The variant label 'wind' is reused in the output files so analyse_wind.py can score it
against 'rain'; decision_rule.json records that the variant is temperature + wind.

Run only if wind helped on validation (trigger fixed before the wind results were seen): for the MLP, wind
passes the pre-written rule in at least one protocol, or its mean validation MAE change is negative in all three.

Usage, from the final_submission folder:
  python scripts/wind_seeds/combexp.py outputs/wind_seeds/combined outputs/wind_seeds/wind_daily.csv 5
  python scripts/wind_seeds/analyse_wind.py outputs/wind_seeds/combined outputs/temperature_seeds
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import windexp as W  # noqa: E402  (imports tempexp and testyear, and patches tempexp.arrays)

T = W.T


def arrays(data, family, lead, variant):
    if variant != 'wind':
        return W._submitted_arrays(data, family, lead, variant)
    extra = pd.concat([T.temperature(data, lead), W.wind_inputs(data, lead)], axis=1)
    from dlnn.rain import model_inputs, run_sequence, static_inputs
    if family == 'MLP':
        return pd.concat([model_inputs(data, lead), extra], axis=1).to_numpy('float32')
    return [run_sequence(data, lead).astype('float32'),
            pd.concat([static_inputs(data, lead), extra], axis=1).to_numpy('float32')]


T.arrays = arrays   # overrides windexp's patch, in this process and in every worker


def main(output, wind_csv, workers):
    os.environ['AGRORAIN_WIND'] = str(wind_csv.resolve())
    output.mkdir(parents=True, exist_ok=False)
    rule = dict(T.DECISION_RULE,
                compared="'temperature + wind' vs 'rain' inputs (label 'wind' in the output files), same family, "
                         "protocol, folds and seeds; predictions averaged over 5 seeds",
                written_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    (output / 'decision_rule.json').write_text(json.dumps(rule, indent=2), encoding='utf-8')
    S = T.SUBMISSION
    config = json.loads((S / 'study.json').read_text(encoding='utf-8'))
    selection = json.loads((S / 'evidence/point_selection.json').read_text(encoding='utf-8'))
    ids = {'B': 'B_expanding', 'C': 'C_month',
           'A': json.loads((S / 'evidence/A_selection.json').read_text(encoding='utf-8'))['selected_A']}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p in ('B', 'A', 'C'):
            t0 = time.perf_counter()
            jobs = [dict(identifier=ids[p], protocol=p, family=f, variant='wind',
                         architecture=selection['architectures'][p][f], training=config['training'],
                         lead=k, fold=fold, seed_index=s, seed=100 * k + fold + 10000 * s)
                    for f in T.FAMILIES for s in T.SEEDS for k in T.LEADS for fold in T.FOLDS]
            pd.concat(pool.map(T.fit, jobs, chunksize=4), ignore_index=True).to_csv(output / f'validation_{p}.csv.gz', index=False)
            print(f'validation {p}: {len(jobs)} fits in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)
        val = pd.concat([pd.read_csv(f, usecols=['protocol', 'family', 'seed_index', 'lead', 'fold', 'best_epoch'])
                         for f in sorted(output.glob('validation_*.csv.gz'))]).drop_duplicates()
        epochs = val.groupby(['protocol', 'family', 'seed_index', 'lead']).best_epoch.median().astype(int)
        jobs = [dict(identifier=ids[p], protocol=p, family='MLP', variant='wind', seed_index=s, lead=k,
                     seed=100 * k + 10000 * s, epochs=int(epochs[p, 'MLP', s, k]),
                     architecture=selection['architectures'][p]['MLP'], training=config['training'])
                for p in ids for s in T.SEEDS for k in T.LEADS]
        t0 = time.perf_counter()
        pd.concat(pool.map(W.testyear.final_fit, jobs, chunksize=2), ignore_index=True).to_csv(
            output / 'test_predictions.csv.gz', index=False)
        print(f'test year: {len(jobs)} final fits in {(time.perf_counter() - t0) / 60:.1f} min '
              f'(total {(time.perf_counter() - started) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
