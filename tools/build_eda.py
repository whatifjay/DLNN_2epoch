"""Builds eda.ipynb in the project folder (run with the project's .venv python)."""
import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []
SUMMARY = open(sys.argv[2], encoding='utf-8').read()

cells += [md("""# Exploratory data analysis: ECMWF forecasts vs SNIRH observations

Goal: understand the inputs (ECMWF IFS 0.25° forecasts from Open-Meteo) and the targets (SNIRH station observations) before building an MLP / RNN.

Data used (run `python clean_ecmwf.py` and `python snirh_data.py` first):
- `data/clean/ecmwf_ifs025_all_stations.csv.gz`: hourly forecasts for 96 stations, leads 0–7 days
- `data/clean/snirh_hourly.csv.gz`: hourly observed precipitation and air temperature (SNIRH, UTC)

Period analysed: **2024-01-01 → 2026-09-30 (UTC)**. In the forecast columns, `_previous_dayN` means *issued N days earlier* (lead N). Lead 1 is used as the reference forecast unless stated, because day 0 is supplementary in this project."""),
code("""import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({'figure.figsize': (11, 4), 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100})
pd.set_option('display.width', 140, 'display.max_columns', 30)
START, END = pd.Timestamp('2024-01-01'), pd.Timestamp('2026-09-30 23:00')
LEADS = range(8)
def fcol(var, lead):
    return var if lead == 0 else f'{var}_previous_day{lead}'

fc = pd.read_csv('data/clean/ecmwf_ifs025_all_stations.csv.gz', parse_dates=['timestamp_utc'])
for f in [c for c in fc.columns if c.endswith('_filled')]:   # mask the 129 filled lead-5/7 hours: not real forecasts
    fc.loc[fc[f], f.removesuffix('_filled')] = np.nan
obs = pd.read_csv('data/clean/snirh_hourly.csv.gz', parse_dates=['timestamp_utc'])
obs = obs[(obs.timestamp_utc >= START) & (obs.timestamp_utc <= END)]
stations = pd.read_csv('stations_meteorologica_in_use.csv')
meta = [json.loads(p.read_text(encoding='utf-8'))
        for p in Path('data/open_meteo/forecast/ecmwf_ifs025').glob('*.metadata.json')]
grid = pd.DataFrame([{'station_code': m['station']['code'],
                      'grid_lat': m['requests'][-1]['returned_coordinates'][0],
                      'grid_lon': m['requests'][-1]['returned_coordinates'][1]} for m in meta])
print(f'Forecasts:    {len(fc):>10,} rows, {fc.station_code.nunique()} stations')
print(f'Observations: {len(obs):>10,} station-hours, {obs.station_code.nunique()} stations')
print(f'Stations in both: {len(set(fc.station_code) & set(obs.station_code))}')"""),
]

cells += [md("## 1. Stations and forecast grid cells"),
code("""st = stations.merge(grid, left_on='code', right_on='station_code')
cells_ = st.groupby(['grid_lat', 'grid_lon']).size()
print(f'{len(st)} stations fall in {len(cells_)} distinct ECMWF grid cells '
      f'({(cells_ > 1).sum()} cells contain 2+ stations, max {cells_.max()} in one cell)')

fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1.4, 1]})
sc = ax[0].scatter(st.longitude, st.latitude, c=st.altitude, cmap='viridis', s=28, zorder=3)
plt.colorbar(sc, ax=ax[0], label='station altitude (m)')
ax[0].scatter(st.grid_lon, st.grid_lat, marker='s', s=90, facecolors='none', edgecolors='grey', label='ECMWF grid cell centre')
ax[0].set(title='Stations (dots) and the grid cells their forecasts come from', xlabel='longitude', ylabel='latitude')
ax[0].legend(loc='lower left'); ax[0].set_aspect(1.25)
ax[1].hist(st.altitude, bins=20, color='C0'); ax[1].set(title='Station altitude', xlabel='m', ylabel='stations')
plt.tight_layout(); plt.show()"""),
code("""# Do stations that share a grid cell get identical forecasts?
shared = st[st.duplicated(['grid_lat', 'grid_lon'], keep=False)].sort_values(['grid_lat', 'grid_lon'])
a, b = shared.iloc[0], shared.iloc[1]
pa = fc[fc.station_code == a.code].set_index('timestamp_utc')
pb = fc[fc.station_code == b.code].set_index('timestamp_utc')
for v in ('precipitation_previous_day1', 'temperature_2m_previous_day1'):
    same = (pa[v] == pb[v]) | (pa[v].isna() & pb[v].isna())
    print(f'{a["name"]} vs {b["name"]} (alt {a.altitude:.0f} m vs {b.altitude:.0f} m): '
          f'{v} identical in {same.mean():.1%} of hours; mean difference {(pa[v] - pb[v]).mean():+.2f}')"""),
]

cells += [md("""## 2. Data availability

The forecasts are complete apart from the start of the archive. The observations are much patchier, so the target side limits how much training data there is."""),
code("""avail = pd.DataFrame({lead: [fc[fcol(v, lead)].notna().mean() * 100 for v in ('precipitation', 'temperature_2m')]
                      for lead in LEADS}, index=['precipitation %', 'temperature %']).round(1)
avail.columns = [f'lead {l}' for l in LEADS]
print('ECMWF availability over the full period (all stations identical):'); display(avail)

months = pd.date_range(START, END, freq='h').to_period('M').value_counts().sort_index()
def monthly_cov(col):
    d = obs.dropna(subset=[col])
    c = d.groupby(['station_code', d.timestamp_utc.dt.to_period('M')]).size().unstack(fill_value=0)
    c = c.reindex(columns=months.index, fill_value=0)
    return c.div(months, axis=1) * 100

fig, ax = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [3, 1.3]})
for a_, col, title in ((ax[0], 'precip_mm', 'precipitation'), (ax[1], 'temp_c', 'air temperature')):
    cov = monthly_cov(col)
    cov = cov.loc[cov.mean(axis=1).sort_values(ascending=False).index]
    im = a_.imshow(cov.values, aspect='auto', cmap='Blues', vmin=0, vmax=100, interpolation='nearest')
    ticks = range(0, len(cov.columns), 3)
    a_.set_xticks(list(ticks)); a_.set_xticklabels([str(cov.columns[i]) for i in ticks], rotation=90)
    a_.set(title=f'SNIRH hourly {title}\\n% of hours observed per month ({len(cov)} stations)', ylabel='station (best coverage at top)')
    a_.set_yticks([]); a_.grid(False)
plt.colorbar(im, ax=ax, label='% of hours', shrink=0.6); plt.show()"""),
code("""n_p = obs.dropna(subset=['precip_mm']).groupby(obs.timestamp_utc.dt.floor('D')).station_code.nunique()
n_t = obs.dropna(subset=['temp_c']).groupby(obs.timestamp_utc.dt.floor('D')).station_code.nunique()
ax = n_p.plot(label='precipitation'); n_t.plot(ax=ax, label='air temperature')
ax.set(title='Number of SNIRH stations reporting each day', ylabel='stations', xlabel=''); ax.legend(); plt.show()
cov_p = obs.groupby('station_code').precip_mm.count() / len(pd.date_range(START, END, freq='h')) * 100
cov_t = obs.groupby('station_code').temp_c.count() / len(pd.date_range(START, END, freq='h')) * 100
print('Stations by overall coverage of the period:')
display(pd.DataFrame({'precipitation': [(cov_p > 0).sum(), (cov_p >= 50).sum(), (cov_p >= 75).sum(), (cov_p >= 90).sum()],
                      'temperature': [(cov_t > 0).sum(), (cov_t >= 50).sum(), (cov_t >= 75).sum(), (cov_t >= 90).sum()]},
                     index=['any data', '≥50%', '≥75%', '≥90%']))"""),
]

cells += [md("## 3. Distributions: forecasts vs observations"),
code("""fig, ax = plt.subplots(1, 3, figsize=(15, 4))
bins = np.arange(-6, 50, 1)
ax[0].hist(fc['temperature_2m_previous_day1'].dropna(), bins=bins, density=True, alpha=.6, label='ECMWF lead 1')
ax[0].hist(obs.temp_c.dropna(), bins=bins, density=True, alpha=.6, label='SNIRH observed')
ax[0].set(title='Hourly temperature', xlabel='°C'); ax[0].legend()

wet_f = fc['precipitation_previous_day1'].dropna(); wet_o = obs.precip_mm.dropna()
pbins = np.arange(0.1, 30, 0.5)
ax[1].hist(wet_f[wet_f > 0], bins=pbins, density=True, alpha=.6, label='ECMWF lead 1')
ax[1].hist(wet_o[wet_o > 0], bins=pbins, density=True, alpha=.6, label='SNIRH observed')
ax[1].set(title='Hourly precipitation, wet hours only', xlabel='mm', yscale='log'); ax[1].legend()

summary = pd.DataFrame({'ECMWF lead 1': [(wet_f > 0).mean() * 100, (wet_f >= 1).mean() * 100, wet_f.mean() * 24 * 365, wet_f.max()],
                        'SNIRH': [(wet_o > 0).mean() * 100, (wet_o >= 1).mean() * 100, wet_o.mean() * 24 * 365, wet_o.max()]},
                       index=['% hours > 0 mm', '% hours ≥ 1 mm', 'implied annual total (mm)', 'max hourly (mm)']).round(1)
ax[2].axis('off'); tbl = ax[2].table(cellText=summary.values, rowLabels=summary.index, colLabels=summary.columns, loc='center')
tbl.scale(1, 1.6); ax[2].set_title('Precipitation summary')
plt.tight_layout(); plt.show()
display(summary)"""),
md("""Precipitation is **zero-inflated**: most hours are dry. Models usually handle this better as a rain/no-rain classification plus an amount, or with daily totals, than as a single hourly regression."""),
code("""fig, ax = plt.subplots(1, 2, figsize=(14, 4))
both_t = obs.dropna(subset=['temp_c'])
f_m = fc.groupby(fc.timestamp_utc.dt.month)['temperature_2m_previous_day1'].mean()
o_m = both_t.groupby(both_t.timestamp_utc.dt.month).temp_c.mean()
f_m.plot(ax=ax[0], marker='o', label='ECMWF (96 stations)'); o_m.plot(ax=ax[0], marker='o', label='SNIRH (temperature stations)')
ax[0].set(title='Seasonal cycle: mean temperature by month', xlabel='month', ylabel='°C'); ax[0].legend()
f_h = fc.groupby(fc.timestamp_utc.dt.hour)['temperature_2m_previous_day1'].mean()
o_h = both_t.groupby((both_t.timestamp_utc - pd.Timedelta('1h')).dt.hour).temp_c.mean()   # SNIRH stamps the end of the hour (§5.1)
f_h.plot(ax=ax[1], marker='o', label='ECMWF'); o_h.plot(ax=ax[1], marker='o', label='SNIRH (shifted to start of hour)')
ax[1].set(title='Daily cycle: mean temperature by hour (UTC)', xlabel='hour UTC', ylabel='°C'); ax[1].legend()
plt.tight_layout(); plt.show()"""),
]

cells += [md("""## 4. Observation quality checks

SNIRH quality flags are empty for every hourly value, so plausibility has to be checked from the values themselves."""),
code("""o = obs.sort_values(['station_code', 'timestamp_utc']).copy()
g = o.groupby('station_code')
o['temp_jump'] = g.temp_c.diff().abs()
o['gap_h'] = g.timestamp_utc.diff().dt.total_seconds() / 3600
run_id = (o.temp_c != g.temp_c.shift()).cumsum()
o['temp_run'] = o.groupby(run_id).temp_c.transform('size')
checks = {
    'temperature > 46 °C (above Portuguese record ≈47 °C; Alentejo extreme)': o.temp_c > 46,
    'temperature < -6 °C': o.temp_c < -6,
    'temperature jump > 8 °C in 1 h': (o.temp_jump > 8) & (o.gap_h == 1),
    'temperature unchanged for ≥ 12 h (stuck sensor?)': (o.temp_run >= 12) & o.temp_c.notna(),
    'precipitation > 30 mm in 1 h': o.precip_mm > 30,
    'precipitation < 0': o.precip_mm < 0,
}
display(pd.DataFrame({'hours': {k: int(v.sum()) for k, v in checks.items()},
                      'stations': {k: o.loc[v, 'station_code'].nunique() for k, v in checks.items()}}))"""),
code("""print('Hottest observed hours:')
display(o.nlargest(8, 'temp_c')[['station_code', 'station_name', 'timestamp_utc', 'temp_c', 'temp_jump']])
print('Wettest observed hours:')
display(o.nlargest(8, 'precip_mm')[['station_code', 'station_name', 'timestamp_utc', 'precip_mm']])"""),
code("""# Look at the context around the hottest reading
top = o.loc[o.temp_c.idxmax()]
win = o[(o.station_code == top.station_code) & (o.timestamp_utc.between(top.timestamp_utc - pd.Timedelta('3D'), top.timestamp_utc + pd.Timedelta('3D')))]
fwin = fc[(fc.station_code == top.station_code) & (fc.timestamp_utc.between(win.timestamp_utc.min(), win.timestamp_utc.max()))]
ax = win.plot(x='timestamp_utc', y='temp_c', label='SNIRH observed', marker='.')
fwin.plot(x='timestamp_utc', y='temperature_2m_previous_day1', ax=ax, label='ECMWF lead 1')
ax.set(title=f'{top.station_name}: 3 days either side of the hottest reading', ylabel='°C', xlabel=''); plt.show()"""),
md("""The 49.2 °C reading at Moinhola is in **January**, right after a 44 °C jump in one hour from 4.8 °C, so it is a sensor error. (There is no forecast for that date; the archive starts on 2 Feb 2024.) The extreme hourly rain values cluster at two stations; the checks below show whether those stations look faulty overall."""),
code("""annual = obs.groupby(['station_code', 'station_name', obs.timestamp_utc.dt.year]).precip_mm.agg(['sum', 'count']).reset_index()
annual = annual[annual['count'] >= 0.9 * 8760]           # (nearly) complete years only
med = annual.groupby('timestamp_utc')['sum'].median()
annual['ratio_to_median'] = annual['sum'] / annual.timestamp_utc.map(med)
print('Median annual precipitation of complete station-years:', med.round(0).to_dict())
display(annual.sort_values('ratio_to_median', ascending=False).head(6).round(2))

# Hours with heavy observed rain while every forecast lead is (almost) dry
jj = obs.merge(fc[['station_code', 'timestamp_utc'] + [fcol('precipitation', l) for l in LEADS]], on=['station_code', 'timestamp_utc'])
dry_fc = jj[[fcol('precipitation', l) for l in LEADS]].max(axis=1) < 0.5
sus = jj[(jj.precip_mm >= 20) & dry_fc]
print(f'{len(sus)} hours with ≥20 mm observed while all 8 forecast leads show < 0.5 mm:')
display(sus.groupby(['station_code', 'station_name']).precip_mm.agg(['size', 'sum', 'max']).sort_values('size', ascending=False))"""),
md("""**Sousel (20K/01UG)** logs ~409 mm over 13–15 Feb 2024 with the forecast at 0.2 mm, and **Évora-Monte (21K/02UG)** totals about 3× the median of complete station-years in 2024 (1,441 mm). Both look like faulty gauges: exclude these periods (or stations) from training, or the model will learn noise."""),
]

cells += [md("""## 5. Forecast vs observation

### 5.1 Time alignment
Both sources are UTC, but an hour-offset error (e.g. whether a value is stamped at the start or end of its hour) would quietly hurt any model. We shift the observations by −3…+3 h and check where the agreement peaks. The peak should be at 0."""),
code("""fc_k = fc[['station_code', 'timestamp_utc', 'temperature_2m_previous_day1', 'precipitation_previous_day1']]
rows = []
for lag in range(-3, 4):
    shifted = obs.assign(timestamp_utc=obs.timestamp_utc + pd.Timedelta(hours=lag))
    j = shifted.merge(fc_k, on=['station_code', 'timestamp_utc'])
    rows.append({'shift (h)': lag,
                 'temperature corr': j[['temp_c', 'temperature_2m_previous_day1']].corr().iloc[0, 1],
                 'precipitation corr': j[['precip_mm', 'precipitation_previous_day1']].corr().iloc[0, 1]})
lag_tbl = pd.DataFrame(rows).set_index('shift (h)').round(3)
display(lag_tbl)
lag_tbl.plot(marker='o', subplots=True, layout=(1, 2), figsize=(12, 3.5), title='Correlation vs observation time shift', legend=False)
plt.show()"""),
md("""Temperature agrees best at **−1 h**, precipitation at 0 h. If SNIRH were in Portuguese local time, the offset would appear only in summer (daylight saving). Split by season:"""),
code("""o_t = obs.dropna(subset=['temp_c'])
local = o_t.timestamp_utc.dt.tz_localize('UTC').dt.tz_convert('Europe/Lisbon')
o_t = o_t.assign(dst=[x.dst() != pd.Timedelta(0) for x in local])
rows = []
for lag in range(-2, 2):
    jl = o_t.assign(timestamp_utc=o_t.timestamp_utc + pd.Timedelta(hours=lag)).merge(fc_k, on=['station_code', 'timestamp_utc'])
    rows.append({'shift (h)': lag, **{('summer time (DST)' if s else 'winter time'): g[['temp_c', 'temperature_2m_previous_day1']].corr().iloc[0, 1]
                                       for s, g in jl.groupby('dst')}})
display(pd.DataFrame(rows).set_index('shift (h)').round(4))"""),
md("""The −1 h peak appears in **both** seasons, so this is not a daylight-saving problem: SNIRH really is UTC. The most likely explanation is that SNIRH stamps each value at the **end** of its hour (the temperature is probably an average over the previous hour), whereas Open-Meteo's `temperature_2m` is the instantaneous value at the timestamp. Open-Meteo's precipitation is also a sum over the preceding hour, which is why rain already lines up at 0 h.

**For modelling:** match SNIRH temperature at hour *T* with the forecast at *T−1* (or the mean of forecasts at *T−1* and *T*). For precipitation the difference between 0 h and −1 h is tiny (0.317 vs 0.312), so its alignment is not really established; at 3-hour or daily resolution it hardly matters."""),
code("""best = {}
for code_, g in obs.dropna(subset=['temp_c']).groupby('station_code'):
    cs = {}
    for lag in (-1, 0):
        jl = g.assign(timestamp_utc=g.timestamp_utc + pd.Timedelta(hours=lag)).merge(fc_k, on=['station_code', 'timestamp_utc']).dropna(subset=['temperature_2m_previous_day1'])
        cs[lag] = jl[['temp_c', 'temperature_2m_previous_day1']].corr().iloc[0, 1] if len(jl) > 100 else np.nan
    best[g.station_name.iloc[0]] = cs
best = pd.DataFrame(best).T.dropna(); best.columns = ['corr at −1 h', 'corr at 0 h']
best['best shift'] = np.where(best['corr at −1 h'] > best['corr at 0 h'], '−1 h', '0 h')
print('Per temperature station:'); display(best.round(4).sort_values('best shift'))"""),
md("""### 5.2 Temperature
From here on, temperature is compared **with the 1-hour shift** found above (observation at T ↔ forecast at T−1). Rain is compared on the same stamps (both are end-of-hour sums)."""),
code("""j = obs.merge(fc.drop(columns=['station_uid', 'station_name']), on=['station_code', 'timestamp_utc'])
j_t = obs.merge(fc.drop(columns=['station_uid', 'station_name']).assign(timestamp_utc=lambda d: d.timestamp_utc + pd.Timedelta('1h')),
                on=['station_code', 'timestamp_utc'])
jt = j_t.dropna(subset=['temp_c', 'temperature_2m_previous_day1'])
err = jt['temperature_2m_previous_day1'] - jt.temp_c
print(f'{len(jt):,} matched station-hours at {jt.station_code.nunique()} stations')
print(f'Lead-1 temperature: bias {err.mean():+.2f} °C, MAE {err.abs().mean():.2f} °C, RMSE {np.sqrt((err**2).mean()):.2f} °C, '
      f'corr {jt[["temp_c", "temperature_2m_previous_day1"]].corr().iloc[0, 1]:.3f}')

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
hb = ax[0].hexbin(jt.temp_c, jt['temperature_2m_previous_day1'], gridsize=60, bins='log', cmap='viridis')
lim = [-5, 48]; ax[0].plot(lim, lim, 'w--', lw=1); ax[0].set(xlim=lim, ylim=lim, xlabel='observed °C', ylabel='ECMWF lead 1 °C', title='Forecast vs observed')
jt.assign(err=err).groupby(jt.timestamp_utc.dt.hour).err.mean().plot(ax=ax[1], marker='o')
ax[1].axhline(0, color='k', lw=.8); ax[1].set(title='Bias by hour of day (forecast − observed)', xlabel='hour UTC', ylabel='°C')
jt.assign(err=err).groupby(jt.timestamp_utc.dt.month).err.mean().plot(ax=ax[2], marker='o')
ax[2].axhline(0, color='k', lw=.8); ax[2].set(title='Bias by month', xlabel='month', ylabel='°C')
plt.tight_layout(); plt.show()"""),
code("""per_st = (jt.assign(err=err).groupby(['station_code', 'station_name'])
          .agg(hours=('err', 'size'), bias=('err', 'mean'), mae=('err', lambda e: e.abs().mean()))
          .reset_index().merge(stations[['code', 'altitude']], left_on='station_code', right_on='code')
          .sort_values('bias'))
display(per_st.drop(columns='code').round(2))
ax = per_st.plot.barh(x='station_name', y='bias', legend=False, figsize=(8, 4))
ax.axvline(0, color='k', lw=.8); ax.set(title='Mean temperature bias per station (forecast − observed)', xlabel='°C', ylabel=''); plt.show()"""),
md("### 5.3 Skill by lead time\nComputed on the same hours for every lead (hours where all eight leads and the observation exist), so the leads are directly comparable."),
code("""t_cols = [fcol('temperature_2m', l) for l in LEADS]
jt_all = j_t.dropna(subset=['temp_c'] + t_cols)
mae_t = pd.Series({l: (jt_all[fcol('temperature_2m', l)] - jt_all.temp_c).abs().mean() for l in LEADS})

# precipitation: daily totals (UTC days with all 24 hours observed and forecast)
p_cols = [fcol('precipitation', l) for l in LEADS]
jp = j.dropna(subset=['precip_mm'] + p_cols)
jp = jp.assign(day=(jp.timestamp_utc - pd.Timedelta('1h')).dt.floor('D'))   # end-of-hour sums: 00:00 belongs to the previous day
d = jp.groupby(['station_code', 'day']).agg(n=('precip_mm', 'size'), obs=('precip_mm', 'sum'), **{c: (c, 'sum') for c in p_cols})
d = d[d.n == 24]
mae_p = pd.Series({l: (d[fcol('precipitation', l)] - d.obs).abs().mean() for l in LEADS})

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
mae_t.plot(ax=ax[0], marker='o'); ax[0].set(title=f'Temperature MAE by lead ({len(jt_all):,} hours)', xlabel='lead (days)', ylabel='°C')
mae_p.plot(ax=ax[1], marker='o', color='C1'); ax[1].set(title=f'Daily precipitation MAE by lead ({len(d):,} station-days)', xlabel='lead (days)', ylabel='mm/day')
plt.tight_layout(); plt.show()
display(pd.DataFrame({'temperature MAE (°C)': mae_t, 'daily precip MAE (mm)': mae_p}).round(3).T)"""),
md("### 5.4 Precipitation: does it rain when the forecast says so?\nDaily totals, wet day = ≥ 1 mm, lead 1."),
code("""wet_o, wet_f = d.obs >= 1, d[fcol('precipitation', 1)] >= 1
hits, misses = (wet_o & wet_f).sum(), (wet_o & ~wet_f).sum()
false_al, correct_neg = (~wet_o & wet_f).sum(), (~wet_o & ~wet_f).sum()
display(pd.DataFrame([[hits, false_al], [misses, correct_neg]], index=['forecast wet', 'forecast dry'],
                     columns=['observed wet', 'observed dry']))
print(f'Wet days observed: {wet_o.mean():.1%}   forecast: {wet_f.mean():.1%}')
print(f'Paired annual totals (same station-days): observed {d.obs.mean() * 365:.0f} mm, ECMWF lead 1 {d[fcol("precipitation", 1)].mean() * 365:.0f} mm')
print(f'Hit rate (POD): {hits / (hits + misses):.2f}   False alarm ratio: {false_al / (hits + false_al):.2f}   '
      f'Frequency bias: {(hits + false_al) / (hits + misses):.2f}')

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.hexbin(np.log1p(d.obs), np.log1p(d[fcol('precipitation', 1)]), gridsize=40, bins='log', cmap='viridis')
m = np.log1p(max(d.obs.max(), d[fcol('precipitation', 1)].max())); ax.plot([0, m], [0, m], 'w--', lw=1)
ax.set(title='Daily precipitation, log1p scale', xlabel='log1p(observed mm)', ylabel='log1p(ECMWF lead 1 mm)'); plt.show()"""),
]

cells += [md("## 6. How related are the leads to each other?\nHighly correlated inputs add little new information to an MLP; this tells you how many leads are worth feeding in."),
code("""fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a_, var in zip(ax, ('temperature_2m', 'precipitation')):
    c = fc[[fcol(var, l) for l in LEADS]].corr()
    im = a_.imshow(c, vmin=0, vmax=1, cmap='viridis')
    a_.set_xticks(range(8)); a_.set_yticks(range(8)); a_.set_xticklabels(LEADS); a_.set_yticklabels(LEADS); a_.grid(False)
    for i in range(8):
        for k in range(8):
            a_.text(k, i, f'{c.iloc[i, k]:.2f}', ha='center', va='center', fontsize=7, color='w' if c.iloc[i, k] < .7 else 'k')
    a_.set(title=f'{var}: correlation between leads', xlabel='lead', ylabel='lead')
plt.colorbar(im, ax=ax, shrink=.8); plt.show()"""),
]

cells += [md("## 7. How much training data is there?\nStation-hours where both the lead-1 forecast and the observation exist, per year."),
code("""size = pd.DataFrame({
    'temperature': j_t.dropna(subset=['temp_c', 'temperature_2m_previous_day1']).groupby(j_t.timestamp_utc.dt.year).size(),
    'precipitation': j.dropna(subset=['precip_mm', 'precipitation_previous_day1']).groupby(j.timestamp_utc.dt.year).size()})
size.loc['total'] = size.sum()
size['temperature stations'] = j_t.dropna(subset=['temp_c']).groupby(j_t.timestamp_utc.dt.year).station_code.nunique()
size['precipitation stations'] = j.dropna(subset=['precip_mm']).groupby(j.timestamp_utc.dt.year).station_code.nunique()
display(size)"""),
md(SUMMARY),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1])
