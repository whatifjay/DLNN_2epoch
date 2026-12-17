"""Apply the pre-written rule to wind vs rain-only (validation), then score the one-time test year.

Usage, from the final_submission folder:
  python scripts/wind_seeds/analyse_wind.py outputs/wind_seeds/experiment outputs/temperature_seeds
The second folder supplies the rain-only runs (validation and test) with identical seeds and rows.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from dlnn.scoring import paired_interval  # noqa: E402

out, base = Path(sys.argv[1]), Path(sys.argv[2])
pd.set_option('display.width', 200, 'display.max_columns', 30)
mae = lambda o, p: float(np.mean(np.abs(o - p)))
rmse = lambda o, p: float(np.sqrt(np.mean((o - p) ** 2)))
print(f"Rule written at {json.loads((out / 'decision_rule.json').read_text())['written_at']}")


def compare(frame, keys, label):
    """Paired seed-averaged comparison of 'wind' against 'rain' for each group in keys."""
    ens = frame.groupby(keys + ['variant', 'sample_id', 'day', 'observed', 'raw'], as_index=False).predicted.mean()
    wide = ens.pivot_table(index=keys + ['sample_id', 'day', 'observed', 'raw'], columns='variant',
                           values='predicted').reset_index()
    rows = []
    for group, g in wide.groupby(keys):
        ci = paired_interval(g.day, np.abs(g.observed - g.wind) - np.abs(g.observed - g.rain))
        rows.append(dict(zip(keys, group), MAE_raw=mae(g.observed, g.raw), MAE_rain=mae(g.observed, g.rain),
                         MAE_wind=mae(g.observed, g.wind), MAE_diff=ci['difference'], low=ci['low_weeks'],
                         high=ci['high_weeks'], RMSE_diff=rmse(g.observed, g.wind) - rmse(g.observed, g.rain)))
    d = pd.DataFrame(rows)
    d['flag'] = np.where(d.high < 0, 'better*', np.where(d.low > 0, 'worse*', ''))
    d['cell'] = d.MAE_diff.map('{:+.4f}'.format) + ' ' + d.flag
    print(f'=== {label}: wind - rain MAE (mm/day), 5-seed averaged; negative = wind helps; * = week interval excludes 0 ===')
    print(d.pivot_table(index=[k for k in keys if k != 'lead'], columns='lead', values='cell', aggfunc='first').to_string(), '\n')
    return d


# ---- Validation decision ---------------------------------------------------------------------------------------
cols = ['sample_id', 'day', 'observed', 'raw', 'predicted', 'protocol', 'family', 'variant', 'seed_index', 'lead', 'fold']
wind = pd.concat([pd.read_csv(f, usecols=cols, parse_dates=['day']) for f in sorted(out.glob('validation_*.csv.gz'))])
rain = pd.concat([pd.read_csv(f, usecols=cols, parse_dates=['day']) for f in sorted(base.glob('validation_*.csv.gz'))])
rain = rain[rain.variant.eq('rain')]
v = pd.concat([wind, rain], ignore_index=True)
assert v.groupby(['protocol', 'family', 'variant', 'seed_index', 'lead', 'fold']).ngroups == 2100
d = compare(v.drop(columns='fold'), ['protocol', 'family', 'lead'], 'VALIDATION')
decisions = []
for (p, f), g in d.groupby(['protocol', 'family']):
    better, worse = int((g.high < 0).sum()), int((g.low > 0).sum())
    keep = better >= 1 and worse == 0 and g.MAE_diff.mean() < 0 and g.RMSE_diff.mean() <= 0
    decisions.append(dict(protocol=p, family=f, better_leads=better, worse_leads=worse,
                          mean_MAE_diff=round(g.MAE_diff.mean(), 4), mean_RMSE_diff=round(g.RMSE_diff.mean(), 4),
                          mean_MAE_rain=round(g.MAE_rain.mean(), 4), mean_MAE_wind=round(g.MAE_wind.mean(), 4),
                          decision='KEEP wind' if keep else 'do not keep'))
dec = pd.DataFrame(decisions)
print('=== Decision (pre-written rule) ===')
print(dec.to_string(index=False), '\n')
d.to_csv(out / 'wind_comparison_validation.csv', index=False)
dec.to_csv(out / 'wind_decision.csv', index=False)

# ---- One-time test year (MLP) -----------------------------------------------------------------------------------
tcols = ['sample_id', 'day', 'observed', 'raw', 'predicted', 'protocol', 'family', 'variant', 'seed_index', 'lead']
tw = pd.read_csv(out / 'test_predictions.csv.gz', usecols=tcols, parse_dates=['day'])
tr = pd.read_csv(base / 'test_predictions.csv.gz', usecols=tcols, parse_dates=['day'])
tr = tr[tr.family.eq('MLP') & tr.variant.eq('rain')]
t = pd.concat([tw, tr], ignore_index=True)
dt = compare(t, ['protocol', 'lead'], 'TEST YEAR, MLP')
per_seed = t.groupby(['protocol', 'variant', 'lead', 'seed_index']).apply(
    lambda g: mae(g.observed, g.predicted), include_groups=False).unstack('variant')
print('Mean test MAE over leads and seeds (mm/day):')
print(per_seed.groupby('protocol').mean().round(4).to_string(), '\n')
print('Mean wind - rain over leads:', dt.groupby('protocol').MAE_diff.mean().round(4).to_dict())
print('\n=== Seeds (of 5) where wind lowers MLP test MAE ===')
print((per_seed.wind < per_seed.rain).groupby(['protocol', 'lead']).sum().unstack('lead').to_string())
dt.to_csv(out / 'wind_comparison_test.csv', index=False)
per_seed.reset_index().to_csv(out / 'wind_test_mae_per_seed.csv', index=False)
