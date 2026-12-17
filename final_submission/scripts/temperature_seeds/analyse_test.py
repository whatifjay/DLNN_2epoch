"""Score the one-time test-year predictions: temperature effect and seed stability."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(os.environ.get('AGRORAIN_SUBMISSION', Path(__file__).resolve().parents[2])).resolve() / 'src'))
from dlnn.scoring import paired_interval  # noqa: E402

out = Path(sys.argv[1])
t = pd.read_csv(out / 'test_predictions.csv.gz', parse_dates=['day'])
t['config'] = t.family + '_' + t.variant
pd.set_option('display.width', 200, 'display.max_columns', 30)
mae = lambda o, p: float(np.mean(np.abs(o - p)))

per_seed = t.groupby(['protocol', 'config', 'lead', 'seed_index']).apply(
    lambda g: mae(g.observed, g.predicted), include_groups=False).rename('MAE')
raw = t[t.config.eq('MLP_rain') & t.seed_index.eq(0)].groupby(['protocol', 'lead']).apply(
    lambda g: mae(g.observed, g.raw), include_groups=False)

print('=== Test MAE (mm/day), mean over 5 seeds, averaged over leads 1-7 ===')
summary = per_seed.groupby(['protocol', 'config']).mean().unstack('config')
summary['raw ECMWF'] = raw.groupby('protocol').mean()
print(summary.round(4).to_string(), '\n')

print('=== Seed spread of test MAE (std over 5 seeds, mean over leads) ===')
print(per_seed.groupby(['protocol', 'config', 'lead']).std().groupby(['protocol', 'config']).mean().unstack('config').round(4).to_string(), '\n')

ens = t.groupby(['protocol', 'config', 'lead', 'sample_id', 'day', 'observed'], as_index=False).predicted.mean()
wide = ens.pivot_table(index=['protocol', 'lead', 'sample_id', 'day', 'observed'], columns='config',
                       values='predicted').reset_index()
rows = []
for (p, k), g in wide.groupby(['protocol', 'lead']):
    for label, a, b in [('temp - rain (MLP)', 'MLP_temp', 'MLP_rain'), ('RNN - MLP (rain)', 'SimpleRNN_rain', 'MLP_rain')]:
        ci = paired_interval(g.day, np.abs(g.observed - g[a]) - np.abs(g.observed - g[b]))
        flag = 'better*' if ci['high_weeks'] < 0 else 'worse*' if ci['low_weeks'] > 0 else ''
        rows.append(dict(protocol=p, comparison=label, lead=k, diff=ci['difference'], low=ci['low_weeks'],
                         high=ci['high_weeks'], cell=f"{ci['difference']:+.4f} {flag}".strip()))
d = pd.DataFrame(rows)
print('=== Paired MAE differences on the test year, 5-seed averaged predictions (* = week interval excludes 0) ===')
print(d.pivot_table(index=['comparison', 'protocol'], columns='lead', values='cell', aggfunc='first').to_string(), '\n')
print('Mean over leads:')
print(d.groupby(['comparison', 'protocol'])['diff'].mean().round(4).unstack('protocol').to_string(), '\n')

w = per_seed.unstack('config')
wins = (w.MLP_rain < w.SimpleRNN_rain).groupby(['protocol', 'lead']).sum().unstack('lead')
print('=== Seeds (of 5) where the rain-only MLP beats the SimpleRNN on the test year ===')
print(wins.to_string())
twins = (w.MLP_temp < w.MLP_rain).groupby(['protocol', 'lead']).sum().unstack('lead')
print('\n=== Seeds (of 5) where temperature lowers MLP test MAE ===')
print(twins.to_string())
d.to_csv(out / 'test_comparisons.csv', index=False)
per_seed.reset_index().to_csv(out / 'test_mae_per_seed.csv', index=False)
