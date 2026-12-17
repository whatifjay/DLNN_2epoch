"""Forecast wind-speed inputs, the same design as the temperature experiment.

Inputs added to the submitted ones: wind_mean (lead-k forecast daily mean 10 m wind, m/s) and wind_range
(daily maximum minus mean). Same data rows, date masks, inner-stopping probe, refit, architectures, training
settings, seeds (100*lead + fold + 10000*s) and final-fit policy as scripts/temperature_seeds. The rain-only
comparison runs are those of the temperature experiment, which reproduce the submitted predictions exactly.

Stages, in one run:
  1. write decision_rule.json (before any fit)
  2. 1,050 validation fits: A/B/C x MLP/SimpleRNN x 5 seeds x 7 leads x 5 folds   -> validation_{A,B,C}.csv.gz
  3. one-time test-year fits for MLP + wind: 3 x 5 seeds x 7 leads              -> test_predictions.csv.gz

Usage, from the final_submission folder (after download_wind.py and build_wind.py):
  python scripts/wind_seeds/windexp.py outputs/wind_seeds/experiment outputs/wind_seeds/wind_daily.csv 5
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'temperature_seeds'))

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

import tempexp as T  # noqa: E402
import testyear      # noqa: E402

_submitted_arrays = T.arrays
_wind = {}


def wind_inputs(data, lead):
    if 'table' not in _wind:
        _wind['table'] = pd.read_csv(os.environ['AGRORAIN_WIND'], parse_dates=['day']).set_index('sample_id')
    w = _wind['table'].loc[data.sample_id.to_numpy()]
    assert (w.day.to_numpy() == data.day.to_numpy()).all() and (w.station_code.to_numpy() == data.station_code.to_numpy()).all()
    mean = w[f'wind_lead{lead}_mean'].to_numpy()
    out = pd.DataFrame({'wind_mean': mean, 'wind_range': w[f'wind_lead{lead}_max'].to_numpy() - mean}, index=data.index)
    assert np.isfinite(out.to_numpy()).all()
    return out


def arrays(data, family, lead, variant):
    if variant != 'wind':
        return _submitted_arrays(data, family, lead, variant)
    extra = wind_inputs(data, lead)
    from dlnn.rain import model_inputs, run_sequence, static_inputs
    if family == 'MLP':
        return pd.concat([model_inputs(data, lead), extra], axis=1).to_numpy('float32')
    return [run_sequence(data, lead).astype('float32'),
            pd.concat([static_inputs(data, lead), extra], axis=1).to_numpy('float32')]


T.arrays = arrays   # used by T.fit and testyear.final_fit in this process and in every worker


def main(output, wind_csv, workers):
    os.environ['AGRORAIN_WIND'] = str(wind_csv.resolve())
    output.mkdir(parents=True, exist_ok=False)
    rule = dict(T.DECISION_RULE, compared="'wind' vs 'rain' inputs, same family, protocol, folds and seeds; "
                                          "predictions averaged over 5 seeds",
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
        pd.concat(pool.map(testyear.final_fit, jobs, chunksize=2), ignore_index=True).to_csv(
            output / 'test_predictions.csv.gz', index=False)
        print(f'test year: {len(jobs)} final fits in {(time.perf_counter() - t0) / 60:.1f} min '
              f'(total {(time.perf_counter() - started) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
