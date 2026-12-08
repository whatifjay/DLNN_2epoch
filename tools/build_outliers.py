"""Builds eda_outliers.ipynb in the project folder (run with the project's .venv python)."""
import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SUMMARY = open(sys.argv[2], encoding='utf-8').read()
C = []

C += [md("""# Outliers, oddities and things out of place

Companion to `eda.ipynb`. Every check here asks the same question: **is this a data error (remove it) or real weather (keep it, the model must learn it)?** The answer usually comes from comparing the station with the forecast, with its neighbours, or with physics.

At the end, all confirmed problems are written to `data/clean/snirh_quality_flags.csv` so the modelling step can exclude them reproducibly.

> **Fixed during this analysis:** four SNIRH station names contain brackets (e.g. `ROSÁRIO (CAPELINS) (22M/03UG)`). The first version of `snirh_data.py` read the wrong bracket as the station code, so Caia, Crato, Rosário and Santo Aleixo were silently dropped from the forecast join. The parser now takes the last bracket; all 96 forecast stations match."""),
code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({'figure.figsize': (11, 4), 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100})
pd.set_option('display.width', 160, 'display.max_columns', 30)
START, END = pd.Timestamp('2024-01-01'), pd.Timestamp('2026-09-30 23:00')
LEADS = range(8)
def fcol(var, lead):
    return var if lead == 0 else f'{var}_previous_day{lead}'

fc = pd.read_csv('data/clean/ecmwf_ifs025_all_stations.csv.gz', parse_dates=['timestamp_utc'])
obs = pd.read_csv('data/clean/snirh_hourly.csv.gz', parse_dates=['timestamp_utc'])
obs = obs[(obs.timestamp_utc >= START) & (obs.timestamp_utc <= END)].sort_values(['station_code', 'timestamp_utc']).reset_index(drop=True)
stations = pd.read_csv('stations_meteorologica_in_use.csv')
P_COLS = [fcol('precipitation', l) for l in LEADS]

# SNIRH temperature is stamped at the end of its hour (eda.ipynb §5.1): compare obs at T with forecast at T-1
fc_t = fc[['station_code', 'timestamp_utc', 'temperature_2m_previous_day1']].assign(
    timestamp_utc=lambda d: d.timestamp_utc + pd.Timedelta('1h'))

flags = []
def flag(code, variable, start, end, reason, severity):
    flags.append(dict(station_code=code, variable=variable, start=pd.Timestamp(start), end=pd.Timestamp(end),
                      reason=reason, severity=severity))

def window(code, centre, days=1):
    c = pd.Timestamp(centre)
    o = obs[(obs.station_code == code) & obs.timestamp_utc.between(c - pd.Timedelta(days=days), c + pd.Timedelta(days=days))]
    f = fc_t[(fc_t.station_code == code) & fc_t.timestamp_utc.between(c - pd.Timedelta(days=days), c + pd.Timedelta(days=days))]
    return o, f"""),
]

C += [md("""## 1. Why most stations go silent in 2025: telemetry

The coverage collapse after January 2025 is not random. The station catalogue has a `telemetria` column: stations **with** telemetry send data automatically; stations **without** it are read manually and their data is published later (if at all)."""),
code("""years = (2024, 2025, 2026)
hours_y = pd.Series({y: len(pd.date_range(max(START, pd.Timestamp(f'{y}-01-01')),
                                          min(END, pd.Timestamp(f'{y}-12-31 23:00')), freq='h')) for y in years})
cov = (obs.dropna(subset=['precip_mm']).groupby(['station_code', obs.timestamp_utc.dt.year]).size()
          .unstack(fill_value=0).reindex(columns=list(years), fill_value=0).div(hours_y) * 100)
cov = stations.set_index('code')[['name', 'telemetria', 'tipo_estacao_automatica', 'status']].join(cov).fillna({y: 0 for y in years})
tbl = cov.groupby('telemetria')[list(years)].median().round(0)
tbl.insert(0, 'stations', cov.groupby('telemetria').size())
tbl.index = tbl.index.map({'SIM': 'with telemetry', 'NÃO': 'without telemetry'})
print('Median % of hours with precipitation observed, by year:'); display(tbl)
ax = tbl[list(years)].T.plot(kind='bar', rot=0, figsize=(7, 3.5))
ax.set(title='Median precipitation coverage by telemetry', ylabel='% of hours', xlabel=''); plt.show()"""),
md("""**Finding:** stations without telemetry (76 of 96) go from 97% coverage in 2024 to 17% in 2025 and **0% in 2026**; stations with telemetry stay near 90–100%. This is a publication lag, not broken sensors. Two consequences:

- Re-downloading SNIRH in a few months may recover much of 2025–2026 for those stations.
- Data is **not missing at random** with respect to station type. A model trained on 2024 and tested on 2026 is tested on a different station mix (mostly telemetry stations). Report test scores per station, or keep the station set fixed across splits."""),
code("""last = obs.groupby('station_code').timestamp_utc.agg(first_obs='min', last_obs='max')
odd = stations[stations.status != 'ATIVA'][['code', 'name', 'status', 'telemetria']].merge(last, left_on='code', right_index=True, how='left')
print('Stations in the target list that the catalogue marks as not active:'); display(odd)
for r in odd.itertuples():
    flag(r.code, 'all', START, END, f'catalogue status {r.status}', 'review')"""),
md("""Four target stations are **suspended (SUSPENSA) or deactivated (DESATIVADA)** in the catalogue, yet they are part of the 96-station extraction list. Their data stops in 2024–2025. One of them, Vendas Novas (21G/01UG), behaves oddly in the rain checks below. These are flagged for review rather than excluded outright."""),
]

C += [md("""## 2. Temperature

### 2.1 Physically impossible values and single-hour spikes"""),
code("""g = obs.groupby('station_code')
prev, nxt = g.temp_c.shift(1), g.temp_c.shift(-1)
dt_prev = (obs.timestamp_utc - g.timestamp_utc.shift(1)).dt.total_seconds() / 3600
dt_next = (g.timestamp_utc.shift(-1) - obs.timestamp_utc).dt.total_seconds() / 3600
spike = (((obs.temp_c - prev).abs() > 6) & ((obs.temp_c - nxt).abs() > 6)
         & (np.sign(obs.temp_c - prev) == np.sign(obs.temp_c - nxt)) & (dt_prev == 1) & (dt_next == 1))
hot = obs.temp_c > 46
# the hour after an impossible value can still be corrupted: flag it if it is > 8 °C away from the same hour the day before
day_before = obs[['station_code', 'timestamp_utc']].merge(
    obs[['station_code', 'timestamp_utc', 'temp_c']].assign(timestamp_utc=lambda d: d.timestamp_utc + pd.Timedelta('24h')),
    on=['station_code', 'timestamp_utc'], how='left').temp_c.values
after_hot = hot.groupby(obs.station_code).shift(1, fill_value=False) & ~hot & ((obs.temp_c - day_before).abs() > 8)
bad = spike | hot | after_hot
bad_t = obs[bad].assign(prev_hour=prev[bad], next_hour=nxt[bad],
                        rule=np.select([hot[bad], after_hot[bad]], ['> 46 °C', 'hour after a > 46 °C value, still > 8 °C off the day before'],
                                       'single-hour spike > 6 °C'))
display(bad_t[['station_code', 'station_name', 'timestamp_utc', 'temp_c', 'prev_hour', 'next_hour', 'rule']])
for r in bad_t.itertuples():
    flag(r.station_code, 'temp_c', r.timestamp_utc, r.timestamp_utc, r.rule, 'exclude')

events = bad_t.drop_duplicates('station_code')
fig, axes = plt.subplots(1, len(events), figsize=(5 * len(events), 3.5), sharey=False)
for ax, r in zip(np.atleast_1d(axes), events.itertuples()):
    o, f = window(r.station_code, r.timestamp_utc)
    ax.plot(o.timestamp_utc, o.temp_c, '.-', label='SNIRH'); ax.plot(f.timestamp_utc, f.temperature_2m_previous_day1, '--', label='ECMWF lead 1')
    ax.scatter([r.timestamp_utc], [r.temp_c], s=120, facecolors='none', edgecolors='red', zorder=5)
    ax.set_title(f'{r.station_name}\\n{r.timestamp_utc:%Y-%m-%d %H:%M}', fontsize=10); ax.tick_params(axis='x', rotation=45)
np.atleast_1d(axes)[0].legend(); np.atleast_1d(axes)[0].set_ylabel('°C'); plt.tight_layout(); plt.show()"""),
md("""- **Moinhola, 24 Jan 2024:** 49.2 °C and 49.1 °C straight after 4.8 °C on a winter morning, above Portugal's all-time record (47.3 °C), followed by 38.9 °C before returning to normal. A sensor or transmission error; all three hours are excluded. (There is no forecast for this date: the archive starts on 2 Feb 2024.)
- **Montargil (May 2025) and Vale do Gaio (Jul 2024):** a single hour drops 11–13 °C and recovers the next hour, with nothing in the forecast. Classic one-sample glitches.

All are excluded. Only 5 hours out of ~360k temperature observations, so the temperature series is generally clean."""),
md("""### 2.2 Large disagreements with the forecast: errors or weather?
A robust z-score of the residual (observed − forecast), per station, using the median and MAD so the outliers don't inflate the scale."""),
code("""jt = obs.dropna(subset=['temp_c']).merge(fc_t, on=['station_code', 'timestamp_utc']).dropna(subset=['temperature_2m_previous_day1'])
jt['resid'] = jt.temp_c - jt.temperature_2m_previous_day1
gr = jt.groupby('station_code').resid
jt['z'] = (jt.resid - gr.transform('median')) / (1.4826 * gr.transform(lambda s: (s - s.median()).abs().median()))
big = jt[jt.z.abs() > 6]
print(f'{len(big)} of {len(jt):,} hours have |robust z| > 6')
c1 = big.groupby('station_name').size().sort_values(ascending=False).rename('hours')
c2 = big.groupby(big.timestamp_utc.dt.date).station_code.nunique().sort_values(ascending=False).head(6).rename('stations affected')
display(c1.to_frame()); display(c2.to_frame())"""),
md("""The big misses are concentrated: Comporta (the only coastal station) has 25 of the 59 hours, and on a few days up to 3 of the 13 temperature stations miss at the same time. A sensor fault wouldn't hit several stations on the same afternoon; a weather event does. The clearest case is 3 August 2025:"""),
code("""day = pd.Timestamp('2025-08-03')
names = ['COMPORTA', 'BARRAGEM DE PEGO DO ALTAR', 'MOINHOLA', 'BARRAGEM DO MARANHÃO']
fig, ax = plt.subplots(figsize=(11, 4.5))
for i, n in enumerate(names):
    e = jt[(jt.station_name == n) & jt.timestamp_utc.between(day + pd.Timedelta('10h'), day + pd.Timedelta('23h'))]
    ax.plot(e.timestamp_utc, e.temp_c, '-o', ms=3, color=f'C{i}', label=f'{n.title()} observed')
    ax.plot(e.timestamp_utc, e.temperature_2m_previous_day1, '--', color=f'C{i}', alpha=.7)
ax.set(title='3 Aug 2025: observed (solid) vs ECMWF lead 1 (dashed)', ylabel='°C'); ax.legend(fontsize=8, ncol=2)
plt.show()

summer = jt[jt.timestamp_utc.dt.month.isin([6, 7, 8])]
prof = summer.groupby([summer.station_name == 'COMPORTA', summer.timestamp_utc.dt.hour]).resid.mean().unstack(0)
prof.columns = ['inland stations (mean)', 'Comporta (coast)']
ax = prof.plot(marker='o', figsize=(9, 3.5)); ax.axhline(0, color='k', lw=.8)
ax.set(title='Summer residual by hour (observed − forecast)', xlabel='hour UTC (obs stamp)', ylabel='°C'); plt.show()"""),
md("""**This is real weather, a sea-breeze front.** On 3 Aug 2025 coastal Comporta (2 m altitude, on the Sado estuary) stayed at ~26 °C while inland stations hit 39–41 °C. In the evening, cool Atlantic air pushed inland and stations near the coast (Pego do Altar, Moinhola) dropped 15 °C in ~4 hours, earlier and faster than the forecast. The 0.25° grid (~25 km) mixes sea and land, so it can't resolve this.

Comporta's summer profile shows the same pattern every day: about 1 °C cooler than forecast in the evening and night, and about 1 °C warmer than forecast in the late morning. **Keep these hours**: this is exactly the kind of local, systematic error a model with station features (altitude, distance to coast, lat/lon) can learn."""),
code("""rid = (obs.temp_c != g.temp_c.shift()).cumsum()
run_len = obs.groupby(rid).temp_c.transform('size')
flat = obs[(run_len >= 6) & obs.temp_c.notna()]
flat_runs = flat.groupby(['station_name', rid[flat.index]]).agg(start=('timestamp_utc', 'min'), hours=('temp_c', 'size'), value=('temp_c', 'first'))
print('Temperature unchanged for 6+ consecutive hours:'); display(flat_runs.droplevel(1).sort_values('hours', ascending=False))
dd = obs.dropna(subset=['temp_c']).groupby(['station_name', obs.timestamp_utc.dt.date]).temp_c.agg(['min', 'max', 'size'])
dd = dd[dd['size'] == 24].assign(range=lambda d: d['max'] - d['min'])
print('Smallest and largest daily ranges (complete days):'); display(pd.concat([dd.nsmallest(3, 'range'), dd.nlargest(3, 'range')]))"""),
md("""- **Flat runs:** a handful of 6–7-hour constant stretches, all overnight between December and April (calm, cloudy or foggy nights). Plausible; not flagged.
- **Daily range:** the 44 °C "range" is the Moinhola error above. A 0.4 °C range at Barragem de Mira on 4 Feb 2026 is a cloudy, rainy winter day. The ~27 °C ranges are dry late-summer days. Nothing else stands out."""),
]

C += [md("""## 3. Precipitation

### 3.1 Phantom rain: heavy rain nobody else saw
A real local thunderstorm can beat the forecast, so the forecast alone isn't enough. A day is flagged only if the station recorded ≥ 30 mm, at least 10× the wettest of the 8 forecast leads, **and** at least 4× the wettest other station that day. It is excluded outright only when it is ≥ 10× every other station; otherwise it goes to review."""),
code("""pj = obs.dropna(subset=['precip_mm']).merge(fc[['station_code', 'timestamp_utc'] + P_COLS], on=['station_code', 'timestamp_utc'])
pj = pj.dropna(subset=[fcol('precipitation', 1)])
daily = (pj.assign(day=pj.timestamp_utc.dt.floor('D'))
           .groupby(['station_code', 'station_name', 'day'])
           .agg(hours=('precip_mm', 'size'), obs=('precip_mm', 'sum'), **{f'lead{l}': (fcol('precipitation', l), 'sum') for l in LEADS}))
daily['wettest_forecast'] = daily[[f'lead{l}' for l in LEADS]].max(axis=1)
# wettest OTHER station on the same day
d_ = daily.reset_index()
top2 = d_.groupby('day').obs.nlargest(2).reset_index(level=0).groupby('day').obs.agg(['max', 'min'])
d_['wettest_other_station'] = np.where(d_.obs >= d_.day.map(top2['max']), d_.day.map(top2['min']), d_.day.map(top2['max']))
daily = d_.set_index(['station_code', 'station_name', 'day'])
rule = (daily.obs >= 30) & (daily.obs >= 10 * (daily.wettest_forecast + 1)) & (daily.obs >= 4 * daily.wettest_other_station)
phantom = daily[rule].reset_index()
print(f'{len(phantom)} station-days with ≥ 30 mm observed, ≥ 10× the wettest forecast lead and ≥ 4× the wettest other station:')
display(phantom[['station_code', 'station_name', 'day', 'obs', 'wettest_forecast', 'wettest_other_station']].round({'obs': 1, 'wettest_forecast': 1, 'wettest_other_station': 1}))
for r in phantom.itertuples():
    sure = r.obs >= 10 * r.wettest_other_station
    flag(r.station_code, 'precip_mm', r.day, r.day + pd.Timedelta('23h'),
         'phantom rain: ≥30 mm/day, ≥10× forecast, ' + ('≥10× any other station' if sure else '4–10× any other station'),
         'exclude' if sure else 'review')

# context for neighbours on the worst day
worst = phantom.sort_values('obs', ascending=False).iloc[0]
same_day = daily.reset_index()
same_day = same_day[same_day.day == worst.day].sort_values('obs', ascending=False)
print(f'All stations on {worst.day:%Y-%m-%d} (top 8 by observed rain):'); display(same_day[['station_name', 'obs', 'lead1']].head(8).round(1))"""),
code("""fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
for a_, (code_, centre) in zip(ax, (('20K/01UG', '2024-02-14'), ('21K/02UG', '2024-03-23'))):
    c = pd.Timestamp(centre)
    w = pj[(pj.station_code == code_) & pj.timestamp_utc.between(c - pd.Timedelta('2D'), c + pd.Timedelta('2D'))]
    a_.bar(w.timestamp_utc, w.precip_mm, width=1 / 24, label='SNIRH observed')
    a_.plot(w.timestamp_utc, w[fcol('precipitation', 1)], color='C1', label='ECMWF lead 1')
    a_.set(title=f'{w.station_name.iloc[0]} around {centre}', ylabel='mm/h'); a_.tick_params(axis='x', rotation=30)
ax[0].legend(); plt.tight_layout(); plt.show()"""),
md("""**Sousel (Feb 2024)** recorded ~200 mm on each of 13 and 15 Feb 2024, close to half a typical year, while the forecasts had at most ~14 mm and no other station recorded more than 15 mm over those three days. **Évora-Monte** does the same repeatedly in March 2024. Tipping-bucket gauges produce this when they are being cleaned, tested or flushed with water. These days are excluded.

**Castelo de Vide, 9 Oct 2024 (195 mm) is different and stays under review.** The rain starts exactly when the forecast's rain starts and falls steadily for 16 hours, which a glitch wouldn't produce. This was around the time Storm Kirk's remnants reached Iberia, and the station sits in the hills of São Mamede, where rain is enhanced. But Beirã, 8 km away, recorded 11 mm, and São Julião, the wettest station nearby, recorded 20 mm. This could be a real storm that a gauge over-counted. It can't be resolved from this data alone."""),
code("""annual = obs.groupby(['station_code', 'station_name', obs.timestamp_utc.dt.year]).precip_mm.agg(['sum', 'count']).reset_index()
annual = annual[annual['count'] >= 0.9 * 8760].rename(columns={'timestamp_utc': 'year', 'sum': 'total_mm'})
annual['x_median'] = annual.total_mm / annual.groupby('year').total_mm.transform('median')
a24 = annual[annual.year == 2024].sort_values('total_mm', ascending=False)
ax = a24.plot.bar(x='station_name', y='total_mm', legend=False, figsize=(15, 3.5), width=.8,
                  color=np.where(a24.x_median > 2.5, 'C3', 'C0'))
ax.axhline(a24.total_mm.median(), color='k', ls='--', lw=.8)
ax.set(title='2024 annual precipitation per station (complete years); red = > 2.5× the median', xlabel='', ylabel='mm')
ax.tick_params(axis='x', labelsize=6); plt.show()
for r in annual[annual.x_median > 2.5].itertuples():
    flag(r.station_code, 'precip_mm', f'{r.year}-01-01', f'{r.year}-12-31 23:00', f'annual total {r.x_median:.1f}× the median', 'review')
display(annual[annual.x_median > 2.5].round(2))"""),
md("""Évora-Monte's 2024 total (1,441 mm) is 3× the median. The next-wettest stations (São Julião, Castelo de Vide, Margem, Alegrete) are 1.6–2× and sit around the Serra de São Mamede in the north, the wettest part of the Alentejo, so they are real. Its March–April 2024 are excluded as over-reading months in §3.2; the rest of 2024 stays under review."""),
md("""### 3.2 Dead gauges: zeros that look valid
The opposite failure, and the most dangerous one: a blocked gauge keeps reporting **0.0 mm**, which looks like a perfectly valid dry hour."""),
code("""# Monthly totals per station, compared with the 5 nearest stations that reported (>= 80% of hours) the same month.
# This uses only observations, so it doesn't bias the data towards the forecast.
cat = pd.read_csv('stations_meteorologica.csv')[['code', 'latitude', 'longitude']].drop_duplicates('code').set_index('code')
mon = (obs.dropna(subset=['precip_mm'])
          .groupby(['station_code', 'station_name', obs.timestamp_utc.dt.to_period('M').rename('month')])
          .precip_mm.agg(hours='size', total='sum').reset_index())
mon['coverage'] = mon.hours / (mon.month.dt.days_in_month * 24)
good = mon[mon.coverage >= 0.8].copy()

def neighbour_median(row, k=5):
    same = good[(good.month == row.month) & (good.station_code != row.station_code)]
    if len(same) < 3:
        return np.nan
    c = cat.loc[row.station_code]; o = cat.loc[same.station_code]
    km = np.hypot(o.latitude.values - c.latitude, (o.longitude.values - c.longitude) * np.cos(np.radians(c.latitude))) * 111
    return float(np.median(same.total.values[np.argsort(km)[:k]]))

good['neighbours_median'] = good.apply(neighbour_median, axis=1)
fmon = (fc.groupby(['station_code', fc.timestamp_utc.dt.to_period('M').rename('month')])[fcol('precipitation', 1)].sum()
          .rename('forecast_total').reset_index())
good = good.merge(fmon, on=['station_code', 'month'], how='left')
dead = good[(good.total <= 5) & (good.neighbours_median >= 30)].sort_values(['station_code', 'month'])
# over-reading: far above the neighbours AND far above the station's own forecast (a real local storm is usually forecast)
over_cand = good[(good.total >= 4 * good.neighbours_median) & (good.total - good.neighbours_median >= 100)]
over = over_cand[over_cand.total >= 2 * over_cand.forecast_total].sort_values(['station_code', 'month'])
cols = ['station_code', 'station_name', 'month', 'coverage', 'total', 'neighbours_median', 'forecast_total']
print(f'Dead gauge: {len(dead)} station-months at {dead.station_code.nunique()} stations with <= 5 mm while the 5 nearest stations had a median >= 30 mm')
display(dead[cols].round({'coverage': 2, 'total': 1, 'neighbours_median': 1, 'forecast_total': 1}))
print('Candidate over-reading months (>= 4x and >= 100 mm more than the 5 nearest stations):')
display(over_cand[cols].assign(flagged=over_cand.index.isin(over.index)).round({'coverage': 2, 'total': 1, 'neighbours_median': 1, 'forecast_total': 1}))
for r in dead.itertuples():
    flag(r.station_code, 'precip_mm', r.month.start_time, r.month.end_time.floor('h'), 'dead gauge: <= 5 mm in a month nearest stations had >= 30 mm', 'exclude')
for r in over.itertuples():
    flag(r.station_code, 'precip_mm', r.month.start_time, r.month.end_time.floor('h'), 'over-reading gauge: >= 4x nearest stations in a month', 'exclude')"""),
code("""ex = dead.sort_values('neighbours_median', ascending=False).iloc[0]
w = obs[(obs.station_code == ex.station_code) & (obs.timestamp_utc.dt.to_period('M') == ex.month)]
near = good[(good.month == ex.month)].assign(km=lambda d: np.hypot(cat.loc[d.station_code].latitude.values - cat.loc[ex.station_code].latitude,
                                                                   (cat.loc[d.station_code].longitude.values - cat.loc[ex.station_code].longitude) * 0.78) * 111)
near = near[near.station_code != ex.station_code].nsmallest(5, 'km')
fig, ax = plt.subplots(figsize=(10, 3.5))
for i, r in enumerate(near.itertuples()):
    n = obs[(obs.station_code == r.station_code) & (obs.timestamp_utc.dt.to_period('M') == ex.month)]
    ax.plot(n.timestamp_utc, n.precip_mm.fillna(0).cumsum(), color='grey', alpha=.6, lw=1, label='5 nearest stations' if i == 0 else None)
ax.plot(w.timestamp_utc, w.precip_mm.fillna(0).cumsum(), color='C3', lw=2.5, label=f'{ex.station_name.title()}')
ax.set(title=f'Cumulative rain, {ex.month}: {ex.station_name.title()} vs its nearest stations', ylabel='mm'); ax.legend(); plt.show()"""),
md("""**Dead gauges** keep reporting 0.0 mm while every station around them fills up. Left in, they would teach a model that heavy rain forecasts are followed by nothing. Some stations stay dead for several months in a row. **Over-reading gauges** are the opposite: Évora-Monte's March–April 2024 and Sousel's February 2024 totals are many times their neighbours' **and** their own forecast, so those whole months are excluded, not just the phantom days. São Barnabé in November 2025 shows why the forecast check matters: it is 6× its neighbours, but that was Storm Claudia, and the forecast itself had ~120 mm at that station, so it's a real local extreme in the Serra do Caldeirão and is kept.

> **Caveat for modelling:** these flags use other stations' observations (and, for phantom rain, the forecast). Applying them to the **test** set too slightly flatters the test score, because the hardest-to-predict hours are removed. Apply them to training data; for the test set, report scores both with and without them."""),
code("""prid = (obs.precip_mm != g.precip_mm.shift()).cumsum()
prl = obs.groupby(prid).precip_mm.transform('size')
drip = obs[(prl >= 12) & (obs.precip_mm > 0)]
drip_runs = drip.groupby(['station_name', prid[drip.index]]).agg(start=('timestamp_utc', 'min'), hours=('precip_mm', 'size'), value=('precip_mm', 'first'))
print('Same non-zero value for 12+ consecutive hours:'); display(drip_runs.droplevel(1).sort_values('hours', ascending=False))
vn = obs[(obs.station_code == '21G/01UG') & (obs.precip_mm > 0)]
print(f'Vendas Novas (suspended): {len(vn)} wet hours, total {vn.precip_mm.sum():.1f} mm; '
      f'largest single hour {vn.precip_mm.max():.1f} mm = {vn.precip_mm.max() / vn.precip_mm.sum():.0%} of everything it recorded')"""),
md("""- **Constant 0.1 mm for 12–22 hours:** steady drizzle is possible, but a slowly dripping gauge looks identical. These are small amounts, so they're left in but worth knowing about.
- **Vendas Novas** (suspended in the catalogue) recorded 72% of all its rain in a single hour (39.9 mm, 24 Jan 2024). It is already flagged via its status; treat its data with suspicion."""),
]

C += [md("""## 4. Quirks of the ECMWF forecast data

### 4.1 Hourly rain is really 3-hourly"""),
code("""one = fc[fc.station_code == fc.station_code.iloc[0]].set_index('timestamp_utc')
s = one[fcol('precipitation', 1)].dropna()
run = (s != s.shift()).cumsum()
runs = pd.DataFrame({'value': s.groupby(run).first(), 'hours': s.groupby(run).size(),
                     'start_hour': s.index.to_series().groupby(run.values).first().dt.hour.values})
wet_runs = runs[runs.value > 0]
print('Length of runs of identical wet values:', wet_runs.hours.value_counts().sort_index().to_dict())
print('Start hour (UTC) of 3-hour runs:', sorted(wet_runs[wet_runs.hours == 3].start_hour.unique()))
res = []
for l in LEADS:
    tt = one[fcol('temperature_2m', l)].dropna(); d2 = tt.diff().diff().abs().shift(-1); h = tt.index.hour  # centred on hour h
    pp = one[fcol('precipitation', l)].dropna(); rr = (pp != pp.shift()).cumsum()
    rl = pd.DataFrame({'v': pp.groupby(rr).first(), 'n': pp.groupby(rr).size()}); rl = rl[rl.v > 0]
    res.append({'lead': l, 'temp kink at 00/03/06…': d2[h % 3 == 0].mean(), 'temp kink at other hours': d2[h % 3 != 0].mean(),
                'temp kink at 00/06/12/18': d2[h % 6 == 0].mean(), 'temp kink at 03/09/15/21': d2[h % 6 == 3].mean(),
                'wet runs: multiple of 3 h (%)': (rl.n % 3 == 0).mean() * 100, 'wet runs: multiple of 6 h (%)': (rl.n % 6 == 0).mean() * 100})
print('Mean |second difference| of temperature (a "kink" in the curve) by hour, and rain run lengths, per lead:')
display(pd.DataFrame(res).set_index('lead').round(2))

wettest = s.rolling(48).sum().idxmax()
seg = s[wettest - pd.Timedelta('47h'): wettest]
ax = seg.plot(drawstyle='steps-mid', figsize=(10, 3.2)); ax.set(title='ECMWF lead-1 precipitation, wettest 48 h at one station', ylabel='mm/h', xlabel='')
plt.show()"""),
md("""Every wet value comes in blocks of exactly 3 (or 6, 9…) identical hours starting at 01, 04, 07 … UTC. Open-Meteo takes ECMWF's **3-hourly** rainfall totals and spreads them evenly over the three hours. At leads 6–7 many blocks are 6 hours long, because ECMWF's output becomes **6-hourly** further into the forecast.

Temperature is not truly hourly either. The curve bends more at 00, 03, 06 … UTC than in between, which is what smooth interpolation between 3-hourly values looks like (6-hourly at leads 6–7). It isn't a straight line, so a simple "is it linear?" test misses it. **For the model:** include the hour of day as a feature, because errors differ between the source hours and the interpolated ones.

**Implication:** the forecast contains no information about *which* hour within a 3-hour block it rained. Modelling hourly rain asks the network to invent detail the input doesn't have. Aggregate rain to 3-hour blocks (00–03, 03–06 … UTC) or to daily totals."""),
md("""### 4.2 Forecasts that change their mind
Successive runs (leads) for the same hour usually agree, but sometimes they disagree hugely. These aren't errors: they show forecast uncertainty, and they're worth knowing about because a model given several leads can learn to trust the newer one."""),
code("""dT = (fc[fcol('temperature_2m', 1)] - fc[fcol('temperature_2m', 2)]).abs()
dP = (fc[fcol('precipitation', 1)] - fc[fcol('precipitation', 2)]).abs()
print('Largest lead-1 vs lead-2 temperature disagreements:')
display(fc.loc[dT.nlargest(4).index, ['station_name', 'timestamp_utc', fcol('temperature_2m', 1), fcol('temperature_2m', 2)]])
print('Largest lead-1 vs lead-2 precipitation disagreements:')
display(fc.loc[dP.nlargest(3).index, ['station_name', 'timestamp_utc', fcol('precipitation', 1), fcol('precipitation', 2)]])

r = fc.loc[dT.idxmax()]
w = fc[(fc.station_code == r.station_code) & fc.timestamp_utc.between(r.timestamp_utc.floor('D'), r.timestamp_utc.floor('D') + pd.Timedelta('23h'))]
ax = w.plot(x='timestamp_utc', y=[fcol('temperature_2m', l) for l in range(0, 5)], figsize=(10, 3.5),
            style=['-', '-', '--', ':', ':'], cmap='viridis')
ax.legend([f'lead {l}' for l in range(5)]); ax.set(title=f'{r.station_name}: one day, five different forecasts', ylabel='°C', xlabel='')
plt.show()"""),
md("""On 19 Sep 2025 the forecasts issued 2+ days ahead expected ~33 °C at the north-eastern stations (Esperança, Alegrete, São Julião). The run issued the day before expected ~21 °C (a cloud or storm signal). Those stations have no temperature sensor, but at the stations that do, the afternoon averaged ~28 °C: close to leads 0–1, with leads 2–3 running 3–5 °C too warm."""),
]

C += [md("## 5. Quality flags for modelling"),
code("""F = pd.DataFrame(flags).sort_values(['severity', 'station_code', 'start']).reset_index(drop=True)
out = Path('data/clean/snirh_quality_flags.csv')
F.to_csv(out, index=False)
print(f'{len(F)} flags written to {out}')
display(F.groupby(['severity', 'reason']).agg(flags=('station_code', 'size'), stations=('station_code', 'nunique')))

def hours_flagged(var):
    sub = F[(F.severity == 'exclude') & F.variable.isin([var, 'all'])]
    return sum(len(obs[(obs.station_code == r.station_code) & obs.timestamp_utc.between(r.start, r.end)][var].dropna()) for r in sub.itertuples())
for var in ('temp_c', 'precip_mm'):
    print(f'{var}: {hours_flagged(var):,} of {obs[var].notna().sum():,} observed hours excluded')"""),
md("""How to use the file in the modelling step: drop every observation whose station, variable and timestamp fall inside an `exclude` row (`variable == 'all'` means both variables). Look at `review` rows before deciding; the inactive stations and Évora-Monte's 2024 rain are the candidates."""),
md(SUMMARY),
]

nb = nbf.v4.new_notebook(cells=C, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1])
