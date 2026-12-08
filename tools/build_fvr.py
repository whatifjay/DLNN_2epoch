"""Builds eda_forecast_vs_reality.ipynb (run with the project's .venv python)."""
import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SUMMARY = open(sys.argv[2], encoding='utf-8').read()
C = []

C += [md("""# Forecast vs what really happened

Companion to `eda.ipynb` and `eda_outliers.ipynb`. Here every comparison is made **like for like**:

- **Temperature:** SNIRH stamps each value at the end of its hour, so observation *T* is compared with forecast *T−1* (`eda.ipynb` §5.1).
- **Rain:** ECMWF rain is a 3-hour total spread over 3 hours, so rain is compared in ECMWF's 3-hour blocks (00–03, 03–06 … UTC) and in days, using `rain_features.rain_day` so the 21–24 block isn't split across two days.
- **Clean data only:** observations flagged `exclude` in `data/clean/snirh_quality_flags.csv` are removed; the 129 filled lead-5/7 forecast hours are masked.

Then rain is put into **intensity categories** (with dummy variables), and the forecast is checked against **named storms and heatwaves** (`data/events/weather_events.csv`, sources in the file).

Outputs for modelling: `data/clean/rain_daily_features.csv.gz` and `data/clean/rain_3h_features.csv.gz`."""),
code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from snirh_data import apply_quality_flags
from rain_features import rain_class, rain_dummies, block_3h, rain_day, HOURLY_LABELS, DAILY_LABELS

plt.rcParams.update({'figure.figsize': (12, 4), 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100})
pd.set_option('display.width', 160, 'display.max_columns', 30)
START, END = pd.Timestamp('2024-01-01'), pd.Timestamp('2026-09-30 23:00')
LEADS = range(8)
def fcol(var, lead):
    return var if lead == 0 else f'{var}_previous_day{lead}'
T_COLS = [fcol('temperature_2m', l) for l in LEADS]
P_COLS = [fcol('precipitation', l) for l in LEADS]

fc = pd.read_csv('data/clean/ecmwf_ifs025_all_stations.csv.gz', parse_dates=['timestamp_utc'])
for f in [c for c in fc.columns if c.endswith('_filled')]:          # mask the filled forecast values
    fc.loc[fc[f], f.removesuffix('_filled')] = np.nan
obs = pd.read_csv('data/clean/snirh_hourly.csv.gz', parse_dates=['timestamp_utc'])
obs = apply_quality_flags(obs[(obs.timestamp_utc >= START) & (obs.timestamp_utc <= END)])
events = pd.read_csv('data/events/weather_events.csv', parse_dates=['start', 'end'])
print(f'{len(events)} events loaded: {events.type.value_counts().to_dict()}')

# temperature: obs at T vs forecast at T-1
jt = obs.dropna(subset=['temp_c']).merge(
    fc[['station_code', 'timestamp_utc'] + T_COLS].assign(timestamp_utc=lambda d: d.timestamp_utc + pd.Timedelta('1h')),
    on=['station_code', 'timestamp_utc'])
# rain: hourly sums on the same end-of-hour stamps, then aggregated
jp = obs.dropna(subset=['precip_mm']).merge(fc[['station_code', 'timestamp_utc'] + P_COLS], on=['station_code', 'timestamp_utc'])
print(f'temperature pairs: {len(jt):,} at {jt.station_code.nunique()} stations; rain pairs: {len(jp):,} at {jp.station_code.nunique()} stations')"""),
code("""def aggregate(df, key, n_needed):
    d = df.assign(period=key)
    g = d.groupby(['station_code', 'period'])
    out = g.precip_mm.agg(['size', 'sum']).rename(columns={'size': 'hours', 'sum': 'obs'})
    for l in LEADS:
        c = fcol('precipitation', l)
        out[f'lead{l}'] = g[c].sum().where(g[c].count() == n_needed)
    return out[out.hours == n_needed].drop(columns='hours').reset_index()

daily = aggregate(jp, rain_day(jp.timestamp_utc), 24).rename(columns={'period': 'day'})
blocks = aggregate(jp, block_3h(jp.timestamp_utc), 3).rename(columns={'period': 'block'})
print(f'complete station-days: {len(daily):,}   complete 3-hour blocks: {len(blocks):,}')"""),
]

C += [md("""## 1. The whole period at a glance
Regional average over the stations that reported that day (same stations and hours for forecast and observation). Shaded: named storms (blue) and heatwaves (red)."""),
code("""tday = (jt.assign(day=jt.timestamp_utc.dt.floor('D')).groupby(['station_code', 'day'])
          .agg(n=('temp_c', 'size'), obs=('temp_c', 'mean'), lead1=(fcol('temperature_2m', 1), 'mean'),
               obs_max=('temp_c', 'max'), lead1_max=(fcol('temperature_2m', 1), 'max')))
tday = tday[tday.n >= 22].reset_index()
reg_t = tday.dropna(subset=['lead1']).groupby('day')[['obs', 'lead1']].mean()
reg_p = daily.dropna(subset=['lead1']).groupby('day').agg(obs=('obs', 'mean'), lead1=('lead1', 'mean'), stations=('obs', 'size'))

def shade(ax):
    for e in events.itertuples():
        ax.axvspan(e.start, e.end + pd.Timedelta('1D'), color='C0' if e.type != 'heatwave' else 'C3', alpha=.12, lw=0)

fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True, gridspec_kw={'height_ratios': [2, 2, 1]})
ax[0].plot(reg_t.index, reg_t.obs, lw=1, label='observed'); ax[0].plot(reg_t.index, reg_t.lead1, lw=1, alpha=.8, label='ECMWF lead 1')
ax[0].set(ylabel='°C', title='Daily mean temperature, temperature stations'); ax[0].legend(loc='upper left'); shade(ax[0])
ax[1].bar(reg_p.index, reg_p.obs, width=1, alpha=.7, label='observed'); ax[1].plot(reg_p.index, reg_p.lead1, color='C1', lw=1, label='ECMWF lead 1')
ax[1].set(ylabel='mm/day', title='Daily rain, mean over reporting stations'); ax[1].legend(loc='upper left'); shade(ax[1])
ax[2].plot(reg_p.index, reg_p.stations, color='grey'); ax[2].set(ylabel='stations', title='Stations behind the rain average')
plt.tight_layout(); plt.show()"""),
code("""win = (pd.Timestamp('2026-01-15'), pd.Timestamp('2026-02-20'))
z = daily[daily.day.between(*win)].groupby('day')[['obs', 'lead1', 'lead3', 'lead5']].mean()
ax = z.obs.plot(kind='bar', width=.9, alpha=.7, figsize=(15, 4.5), label='observed')
for l, s in (('lead1', '-'), ('lead3', '--'), ('lead5', ':')):
    ax.plot(range(len(z)), z[l].values, s, color='k' if l == 'lead1' else 'C1', label=f'ECMWF {l}')
ax.set_xticks(range(len(z))); ax.set_xticklabels([d.strftime('%d %b') for d in z.index], rotation=90)
for e in events[(events.end >= win[0]) & (events.start <= win[1])].itertuples():
    i = (min(max(e.start, win[0]), win[1]) - win[0]).days
    ax.annotate(e.event.replace('Storm ', ''), (i, z.obs.max() * 1.02), fontsize=8, rotation=45)
ax.set(title='The Jan–Feb 2026 storm train in the Alentejo: observed vs forecast at 1, 3 and 5 days ahead', ylabel='mm/day (station mean)')
ax.legend(loc='center right'); plt.tight_layout(); plt.show()"""),
md("""Storm Kristin hit hardest around Leiria (not in the Alentejo) on 28 January 2026, with gusts of 156 km/h measured by IPMA there. Kristin was mainly a **wind** storm; in the Alentejo it brought ~34 mm per station over two days (see §4). The biggest rain came with Leonardo (4–7 Feb), which produced the wettest day in the whole dataset (4 Feb 2026), followed by Marta (7–10 Feb). IPMA classed February 2026 as the wettest February in 47 years."""),
]

C += [md("""## 2. Temperature: forecast vs observed (correctly aligned)"""),
code("""def scores(o, f):
    e = f - o
    return pd.Series({'bias': e.mean(), 'MAE': e.abs().mean(), 'RMSE': np.sqrt((e ** 2).mean()), 'corr': np.corrcoef(o, f)[0, 1], 'n': len(e)})

rows = {}
for l in LEADS:
    m = jt[fcol('temperature_2m', l)].notna()
    rows[f'lead {l}'] = scores(jt.temp_c[m], jt[fcol('temperature_2m', l)][m])
temp_scores = pd.DataFrame(rows).T
display(temp_scores.round(3))

# what the earlier (unshifted) comparison gave, for reference
un = obs.dropna(subset=['temp_c']).merge(fc[['station_code', 'timestamp_utc', fcol('temperature_2m', 1)]], on=['station_code', 'timestamp_utc']).dropna(subset=['temp_c', fcol('temperature_2m', 1)])
print(f"Lead-1 MAE without the 1-hour shift: {(un[fcol('temperature_2m', 1)] - un.temp_c).abs().mean():.3f} °C  "
      f"→ with the shift: {temp_scores.loc['lead 1', 'MAE']:.3f} °C")"""),
code("""e1 = (jt[fcol('temperature_2m', 1)] - jt.temp_c).rename('err')
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
hb = ax[0].hexbin(jt.temp_c, jt[fcol('temperature_2m', 1)], gridsize=60, bins='log', cmap='viridis')
ax[0].plot([-5, 46], [-5, 46], 'w--', lw=1); ax[0].set(xlabel='observed °C', ylabel='ECMWF lead 1 °C', title='Forecast vs observed (hourly)')
e1.groupby(jt.timestamp_utc.dt.hour).mean().plot(ax=ax[1], marker='o'); ax[1].axhline(0, color='k', lw=.8)
ax[1].set(title='Bias by hour (forecast − observed)', xlabel='hour UTC (observation stamp)', ylabel='°C')
e1.groupby(jt.timestamp_utc.dt.month).mean().plot(ax=ax[2], marker='o'); ax[2].axhline(0, color='k', lw=.8)
ax[2].set(title='Bias by month', xlabel='month', ylabel='°C'); plt.tight_layout(); plt.show()"""),
]

C += [md("""## 3. Rain categories and dummy variables

Each rain amount is turned into a category, and each category becomes its own 0/1 column ("dummy variable"):

| Scale | Category | Range | Standard |
|---|---|---|---|
| per hour (mean rate in a 3-hour block) | dry | 0 mm/h | |
| | light | > 0 and < 2.5 mm/h | AMS / UK Met Office intensity classes |
| | moderate | 2.5 – 7.6 mm/h | |
| | heavy | 7.6 – 50 mm/h | |
| | violent | ≥ 50 mm/h | |
| per day | dry | < 1 mm | ETCCDI climate indices (R1mm, R10mm, R20mm) |
| | light | 1 – 10 mm | |
| | heavy | 10 – 20 mm | |
| | very_heavy | ≥ 20 mm | |

For the 3-hour blocks the rate is the block total ÷ 3, which matches how ECMWF itself spreads its 3-hour totals. The thresholds live in `rain_features.py`, so changing a definition there changes it everywhere."""),
code("""daily['obs_class'] = rain_class(daily.obs, 'daily')
for l in LEADS:
    daily[f'lead{l}_class'] = rain_class(daily[f'lead{l}'], 'daily')
blocks['obs_class'] = rain_class(blocks.obs / 3, 'hourly')
for l in LEADS:
    blocks[f'lead{l}_class'] = rain_class(blocks[f'lead{l}'] / 3, 'hourly')

daily_feat = pd.concat([daily, rain_dummies(daily.obs, 'daily', 'obs'), rain_dummies(daily.lead1, 'daily', 'lead1')], axis=1)
print('Example rows with the dummy columns (observed = target side, lead1 = input side):')
display(daily_feat[(daily_feat.obs > 0) & daily_feat.lead1.notna()].sample(5, random_state=1)[['station_code', 'day', 'obs', 'obs_class', 'lead1', 'lead1_class']
                                                + [c for c in daily_feat.columns if c.startswith(('obs_', 'lead1_')) and c not in ('obs_class', 'lead1_class')]])

dist = pd.DataFrame({'observed': daily.obs_class.value_counts(normalize=True), 'ECMWF lead 1': daily.lead1_class.value_counts(normalize=True)}).reindex(DAILY_LABELS) * 100
dist3 = pd.DataFrame({'observed': blocks.obs_class.value_counts(normalize=True), 'ECMWF lead 1': blocks.lead1_class.value_counts(normalize=True)}).reindex(HOURLY_LABELS) * 100
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
dist.plot.bar(ax=ax[0], rot=0, logy=True); ax[0].set(title='Daily categories (% of station-days)', ylabel='% (log scale)')
dist3.plot.bar(ax=ax[1], rot=0, logy=True); ax[1].set(title='3-hour block categories (% of blocks)', ylabel='% (log scale)')
plt.tight_layout(); plt.show()
display(pd.concat({'daily %': dist.round(2), '3-hour %': dist3.round(3)}, axis=1))"""),
code("""def confusion(o, f, labels, title, ax):
    ct = pd.crosstab(pd.Categorical(o, labels), pd.Categorical(f, labels), dropna=False).reindex(index=labels, columns=labels, fill_value=0)
    pct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100
    ax.imshow(pct.values, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, '—' if np.isnan(pct.values[i, j]) else f'{pct.values[i, j]:.0f}%\\n({ct.values[i, j]:,})', ha='center', va='center', fontsize=8,
                    color='white' if pct.values[i, j] > 60 else 'black')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set(xlabel='forecast category (lead 1)', ylabel='observed category', title=title); ax.grid(False)
    return ct

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
ct_d = confusion(daily.obs_class, daily.lead1_class, DAILY_LABELS, 'Daily: what was observed (rows) vs forecast (columns)', ax[0])
m3 = blocks.lead1.notna()
ct_3 = confusion(blocks.obs_class[m3], blocks.lead1_class[m3], HOURLY_LABELS, '3-hour blocks: observed vs forecast', ax[1])
plt.tight_layout(); plt.show()
print('Rows sum to 100%: e.g. the "very_heavy" row shows what the forecast said on the days that really were very heavy.')"""),
code("""def exceedance_scores(o, f, thresholds, unit):
    out = {}
    for t in thresholds:
        O, F = o >= t, f >= t
        h, mi, fa = (O & F).sum(), (O & ~F).sum(), (~O & F).sum(); n = len(o)
        hr = (h + mi) * (h + fa) / n
        out[f'≥ {t} {unit}'] = {'observed %': O.mean() * 100, 'forecast %': F.mean() * 100,
                                'POD (hit rate)': h / (h + mi), 'FAR (false alarms)': fa / (h + fa) if h + fa else np.nan,
                                'CSI': h / (h + mi + fa), 'ETS': (h - hr) / (h + mi + fa - hr), 'freq. bias': (h + fa) / (h + mi)}
    return pd.DataFrame(out).T

d1 = daily.dropna(subset=['lead1'])
print('Daily rain, lead 1:'); display(exceedance_scores(d1.obs, d1.lead1, [1, 10, 20, 40], 'mm/day').round(3))
b1 = blocks.dropna(subset=['lead1'])
print('3-hour blocks, lead 1 (thresholds on the block total):'); display(exceedance_scores(b1.obs, b1.lead1, [0.3, 3, 7.5, 22.8], 'mm/3h').round(3))
ets = pd.DataFrame({l: exceedance_scores(daily.dropna(subset=[f'lead{l}']).obs, daily.dropna(subset=[f'lead{l}'])[f'lead{l}'], [1, 10, 20], 'mm/day')['ETS'] for l in LEADS}).T
ax = ets.plot(marker='o', figsize=(8, 3.5)); ax.set(title='Equitable threat score by lead (1 = perfect, 0 = no skill)', xlabel='lead (days)', ylabel='ETS'); plt.show()"""),
md("""How to read the scores: **POD** is the share of real events the forecast caught; **FAR** is the share of forecast events that didn't happen; **CSI** and **ETS** combine both (ETS also discounts lucky hits, so 0 means no better than chance); **frequency bias** above 1 means the forecast predicts that category too often. Pearson correlation is a poor measure for rain, because most values are zero."""),
]

C += [md("""## 4. Storms and heatwaves: did the forecast see them coming?

For each event window, the observed rain (or temperature) is compared with the forecasts issued 1, 3 and 5 days earlier, over the same stations and days. Named storms are named by the whole SW-Europe group (IPMA, AEMET, Météo-France…), so some of them barely touched the Alentejo; the table shows which ones did."""),
code("""rows = []
for e in events.itertuples():
    days = pd.date_range(e.start, e.end, freq='D')
    if e.type == 'heatwave':
        s = tday[tday.day.isin(days)]
        if s.empty:
            continue
        rows.append({'event': e.event, 'type': e.type, 'start': e.start.date(), 'days': len(days), 'stations': s.station_code.nunique(),
                     'observed': s.obs_max.mean(), 'lead1': s.lead1_max.mean(), 'unit': '°C mean daily max'})
    else:
        s = daily[daily.day.isin(days)].dropna(subset=['lead1', 'lead3', 'lead5'])
        if s.empty:
            continue
        tot = s.groupby('station_code')[['obs', 'lead1', 'lead3', 'lead5']].sum()
        rows.append({'event': e.event, 'type': e.type, 'start': e.start.date(), 'days': len(days), 'stations': len(tot),
                     'observed': tot.obs.mean(), 'lead1': tot.lead1.mean(), 'lead3': tot.lead3.mean(), 'lead5': tot.lead5.mean(),
                     'wettest station': tot.obs.max(), 'unit': 'mm per station (event total)'})
ev_tbl = pd.DataFrame(rows)
storms = ev_tbl[ev_tbl.type != 'heatwave'].sort_values('observed', ascending=False)
storms['hit the Alentejo (≥ 20 mm)'] = storms.observed >= 20
display(storms.drop(columns=['type', 'unit']).round(1))
display(ev_tbl[ev_tbl.type == 'heatwave'][['event', 'start', 'days', 'stations', 'observed', 'lead1', 'unit']].round(1))"""),
code("""top = storms[storms['hit the Alentejo (≥ 20 mm)']].sort_values('start')
x = np.arange(len(top)); w = .2
fig, ax = plt.subplots(figsize=(14, 4.5))
for i, (c, lab) in enumerate((('observed', 'observed'), ('lead1', '1 day ahead'), ('lead3', '3 days ahead'), ('lead5', '5 days ahead'))):
    ax.bar(x + (i - 1.5) * w, top[c], w, label=lab, color='C0' if c == 'observed' else plt.cm.Oranges(0.85 - 0.2 * (i - 1)))
ax.set_xticks(x); ax.set_xticklabels([f"{n.replace('Storm ', '')}\\n{d:%b %Y}" for n, d in zip(top.event, top.start)], fontsize=8)
ax.set(title='Storms that brought ≥ 20 mm to the Alentejo: rain per station, observed vs forecast', ylabel='mm per station'); ax.legend()
plt.tight_layout(); plt.show()"""),
code("""# Is the forecast worse during storms and heatwaves than on ordinary days?
storm_days = set()
for e in events[events.type != 'heatwave'].itertuples():
    storm_days |= set(pd.date_range(e.start, e.end, freq='D'))
heat_days = set()
for e in events[events.type == 'heatwave'].itertuples():
    heat_days |= set(pd.date_range(e.start, e.end, freq='D'))
d1 = daily.dropna(subset=['lead1']).assign(storm=lambda d: d.day.isin(storm_days))
comp = d1.groupby('storm').apply(lambda g: pd.Series({'station-days': len(g), 'mean observed mm': g.obs.mean(),
                                                      'MAE mm': (g.lead1 - g.obs).abs().mean(),
                                                      'bias mm': (g.lead1 - g.obs).mean()}), include_groups=False)
comp.index = comp.index.map({True: 'storm windows', False: 'other days'})
print('Daily rain, lead 1:'); display(comp.round(2))
t1 = tday.dropna(subset=['lead1']).assign(heat=lambda d: d.day.isin(heat_days), err=lambda d: d.lead1_max - d.obs_max)
hc = t1.groupby('heat').err.agg(['size', 'mean', lambda s: s.abs().mean()]).rename(columns={'size': 'station-days', 'mean': 'bias of daily max °C', '<lambda_0>': 'MAE of daily max °C'})
hc.index = hc.index.map({True: 'heatwave days', False: 'other days'})
print('Daily maximum temperature, lead 1:'); display(hc.round(2))"""),
]

C += [md("""## 5. Event dummy variables and the feature files

Two more 0/1 columns mark whether a day falls in a named-storm window or a heatwave window.

> **Leakage warning.** The windows here were defined **after the fact** (from bulletins and news). A model may only use an event flag if it was known when the forecast was made. Storms are usually named 1–3 days before impact and IPMA issues heat warnings a few days ahead, so a flag can be legitimate for short leads if it is based on the **naming or warning date**, not on the observed impact. The safest use is for analysis (as above) or to weight or stratify the evaluation. The forecast itself already carries the storm signal."""),
code("""def event_cols(days):
    d = pd.Series(pd.to_datetime(days))
    out = pd.DataFrame({'named_storm': 0, 'heatwave': 0, 'event_name': ''}, index=d.index)
    for e in events.itertuples():
        m = d.between(e.start, e.end)
        out.loc[m, 'heatwave' if e.type == 'heatwave' else 'named_storm'] = 1
        out.loc[m, 'event_name'] = np.where(out.loc[m, 'event_name'] == '', e.event, out.loc[m, 'event_name'] + '; ' + e.event)
    return out

lead_dummies = [rain_dummies(daily[f'lead{l}'], 'daily', f'lead{l}') for l in LEADS]
daily_out = pd.concat([daily, rain_dummies(daily.obs, 'daily', 'obs')] + lead_dummies + [event_cols(daily.day)], axis=1)
block_dummies = [rain_dummies(blocks[f'lead{l}'] / 3, 'hourly', f'lead{l}') for l in LEADS]
blocks_out = pd.concat([blocks, rain_dummies(blocks.obs / 3, 'hourly', 'obs')] + block_dummies + [event_cols(blocks.block.dt.floor('D'))], axis=1)
daily_out.to_csv('data/clean/rain_daily_features.csv.gz', index=False, compression='gzip')
blocks_out.to_csv('data/clean/rain_3h_features.csv.gz', index=False, compression='gzip')
print(f'rain_daily_features: {daily_out.shape[0]:,} station-days × {daily_out.shape[1]} columns')
print(f'rain_3h_features:    {blocks_out.shape[0]:,} station-blocks × {blocks_out.shape[1]} columns')
print('Days in a named-storm window:', daily_out.drop_duplicates('day').named_storm.sum(), ' heatwave days:', daily_out.drop_duplicates('day').heatwave.sum())"""),
md(SUMMARY),
]

nb = nbf.v4.new_notebook(cells=C, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1])
