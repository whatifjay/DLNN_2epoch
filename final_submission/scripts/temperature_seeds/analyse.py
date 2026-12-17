"""Apply the pre-written decision rule and summarise seed stability (validation only)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUBMISSION = Path(os.environ.get('AGRORAIN_SUBMISSION', Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(SUBMISSION / 'src'))
from dlnn.scoring import paired_interval  # noqa: E402

out = Path(sys.argv[1])
rule = json.loads((out / 'decision_rule.json').read_text(encoding='utf-8'))
frames = [pd.read_csv(f, parse_dates=['day']) for f in sorted(out.glob('validation_*.csv.gz'))]
v = pd.concat(frames, ignore_index=True)
pd.set_option('display.width', 200, 'display.max_columns', 30)
print(f"Rule written at {rule['written_at']}. Rows: {len(v):,}. Protocols: {sorted(v.protocol.unique())}")
print(f"Fits: {v.groupby(['protocol','family','variant','seed_index','lead','fold']).ngroups}, "
      f"median {v.groupby(['protocol','family','variant','seed_index','lead','fold']).seconds.first().median():.1f} s each\n")

key = ['protocol', 'family', 'variant', 'lead']
mae = lambda o, p: float(np.mean(np.abs(o - p)))
rmse = lambda o, p: float(np.sqrt(np.mean((o - p) ** 2)))

# ---- Seed stability -------------------------------------------------------------------------------------------
per_seed = v.groupby(key + ['seed_index']).apply(lambda g: mae(g.observed, g.predicted), include_groups=False).rename('MAE')
stab = per_seed.groupby(key).agg(['mean', 'std', 'min', 'max'])
stab['range'] = stab['max'] - stab['min']
print('=== Seed stability: validation MAE (mm/day) over 5 seeds, rain-only inputs ===')
rain = stab.xs('rain', level='variant')
print(rain[['mean', 'std', 'range']].unstack('lead').round(4).to_string(), '\n')

w = per_seed.xs('rain', level='variant').unstack('family')
w['MLP_better'] = w.MLP < w.SimpleRNN
wins = w.groupby(['protocol', 'lead']).MLP_better.sum().unstack('lead')
print('=== Seeds (of 5) where the MLP beats the SimpleRNN, rain-only ===')
print(wins.to_string(), '\n')
gap = (w.SimpleRNN - w.MLP).groupby(['protocol', 'lead']).agg(['mean', 'min', 'max']).unstack('lead')
print('=== RNN minus MLP MAE across seeds (positive = MLP better): mean ===')
print(gap['mean'].round(4).to_string(), '\n')

# Single-seed (submitted, seed 0) vs 5-seed spread of the MLP-RNN gap
print('=== Seed-0 (submitted seed) vs 5-seed mean, rain-only MLP MAE ===')
s0 = per_seed.xs(('rain', 0), level=('variant', 'seed_index')).xs('MLP', level='family').unstack('lead')
print(pd.concat({'seed 0': s0, '5-seed mean': rain.xs('MLP', level='family')['mean'].unstack('lead')}).round(4).to_string(), '\n')

# ---- Temperature decision (seed-averaged predictions) ----------------------------------------------------------
ens = v.groupby(key + ['fold', 'sample_id', 'day', 'observed', 'raw'], as_index=False).predicted.mean()
wide = ens.pivot_table(index=['protocol', 'family', 'lead', 'fold', 'sample_id', 'day', 'observed', 'raw'],
                       columns='variant', values='predicted').reset_index()
rows = []
for (p, fam, lead), g in wide.groupby(['protocol', 'family', 'lead']):
    diff = np.abs(g.observed - g.temp) - np.abs(g.observed - g.rain)
    ci = paired_interval(g.day, diff)
    rows.append(dict(protocol=p, family=fam, lead=lead, rows=len(g),
                     MAE_raw=mae(g.observed, g.raw), MAE_rain=mae(g.observed, g.rain), MAE_temp=mae(g.observed, g.temp),
                     MAE_diff=ci['difference'], low=ci['low_weeks'], high=ci['high_weeks'],
                     RMSE_diff=rmse(g.observed, g.temp) - rmse(g.observed, g.rain)))
d = pd.DataFrame(rows)
d['flag'] = np.where(d.high < 0, 'better*', np.where(d.low > 0, 'worse*', ''))
print('=== Temperature vs rain-only, seed-averaged validation (temp - rain; negative = temperature helps) ===')
show = d.assign(MAE_diff=d.MAE_diff.map('{:+.4f}'.format) + ' ' + d.flag).pivot_table(
    index=['protocol', 'family'], columns='lead', values='MAE_diff', aggfunc='first')
print(show.to_string(), '\n')
decisions = []
for (p, fam), g in d.groupby(['protocol', 'family']):
    better, worse = int((g.high < 0).sum()), int((g.low > 0).sum())
    keep = better >= 1 and worse == 0 and g.MAE_diff.mean() < 0 and g.RMSE_diff.mean() <= 0
    decisions.append(dict(protocol=p, family=fam, better_leads=better, worse_leads=worse,
                          mean_MAE_diff=round(g.MAE_diff.mean(), 4), mean_RMSE_diff=round(g.RMSE_diff.mean(), 4),
                          mean_MAE_rain=round(g.MAE_rain.mean(), 4), mean_MAE_temp=round(g.MAE_temp.mean(), 4),
                          decision='KEEP temperature' if keep else 'do not keep'))
dec = pd.DataFrame(decisions)
print('=== Decision (pre-written rule) ===')
print(dec.to_string(index=False))
d.to_csv(out / 'temperature_comparison.csv', index=False)
dec.to_csv(out / 'temperature_decision.csv', index=False)
stab.reset_index().to_csv(out / 'seed_stability.csv', index=False)
wins.to_csv(out / 'mlp_vs_rnn_seed_wins.csv')
