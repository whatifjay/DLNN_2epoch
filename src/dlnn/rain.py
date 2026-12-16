"""Model-ready table for daily rain correction, plus scoring and a small logistic regression.

One row per forecast station and rain day D (00-24 UTC, SNIRH's end-of-hour stamps: dlnn.features.rain_day)
with a complete observed day (24 hours after the exclude quality flags). Built from data/interim:

  target     obs_mm, obs_class (dry < 1 | light < 10 | heavy < 20 | very_heavy >= 20 mm), wet (>= 1 mm)
  inputs     rain_lead{k}             ECMWF lead-k daily total (only when all 24 hours exist)
             rain_lead{k}_b{j}        the day's 8 three-hour blocks, j = 0..7 = 00-03 ... 21-24 UTC
             rain_lead{k}_region      mean lead-k daily total over all 96 forecast stations (storm scale)
             temp_lead{k}_mean/_max   lead-k 2 m temperature over the day (showery/convective hint)
             temp_lead{k}_min         lead-k minimum 2 m temperature over the day
             temp_lead{k}_prev_mean   lead-k mean temperature of the day before D (an older run, so leak-free)
             obs_mm_d{j}              observed total j days before D (antecedent rain, see LEAKAGE below)
             doy_sin/cos, latitude, longitude, altitude_m
  grouping   station_code, grid_cell (stations in one cell get identical rain inputs), telemetry
  split      'train' Feb 2024 - 22 Sep 2025, 'gap' 23-30 Sep 2025 (used by neither), 'test' Oct 2025 - Sep 2026

LEAKAGE: lead k is the run issued about k days before D. A model for lead k may use runs k..7 only
(newer runs don't exist yet) and observations obs_mm_d{j} with j >= k + 1 only. In practice the
76 stations without telemetry publish months late, so antecedent observations are only realistic
inputs at the 20 telemetry stations.

Usage:  python scripts/build_rain_table.py   -> data/processed/rain_daily_model.csv.gz
"""
import numpy as np
import pandas as pd

from dlnn.features import DAILY_LABELS, rain_class, rain_day
from dlnn.paths import ECMWF_COMBINED, RAIN_TABLE, SNIRH_HOURLY, STATIONS_IN_USE
from dlnn.snirh import apply_quality_flags
from dlnn.temperature import grid_cell

LEADS = range(8)
TEST_START = pd.Timestamp('2025-10-01')
GAP_DAYS = 8      # training days dropped before the test year: a lead-7 test input is issued up to 7 days before its day,
                  # so no training target may be observed after the earliest test input was issued
FIRST_DAY, LAST_DAY = pd.Timestamp('2024-01-01'), pd.Timestamp('2026-09-30')
THRESHOLDS = {'light': 1.0, 'heavy': 10.0, 'very_heavy': 20.0}       # lower edge of each wet class (mm/day)


def _col(var, k):
    return var if k == 0 else f'{var}_previous_day{k}'


def build_rain_table(apply_flags=True, fc=None, obs=None, stations=None, revised_calendar=None):
    """The model table. apply_flags=False keeps the observations notebook 02 flags 'exclude' (used to score the
    test year without the flags, notebook 10). fc / obs / stations default to the interim ECMWF table, the parsed
    SNIRH hours and the station catalogue; tests pass small frames instead."""
    fc = pd.read_csv(ECMWF_COMBINED, parse_dates=['timestamp_utc']) if fc is None else fc.copy()
    st = pd.read_csv(STATIONS_IN_USE) if stations is None else stations.copy()
    if revised_calendar is not None and fc.duplicated(['station_code', 'timestamp_utc']).any():
        raise ValueError('Duplicate forecast station/hour keys')
    for flag in [c for c in fc.columns if c.endswith('_filled')]:
        fc.loc[fc[flag], flag.removesuffix('_filled')] = np.nan
    fc['day'] = rain_day(fc.timestamp_utc)
    fc['block'] = (fc.timestamp_utc - pd.Timedelta('1h')).dt.hour // 3
    first, last = revised_calendar if revised_calendar is not None else (FIRST_DAY, LAST_DAY)
    fc = fc[fc.day.between(first, last)]

    # observed daily totals (complete days only)
    obs = pd.read_csv(SNIRH_HOURLY, parse_dates=['timestamp_utc']) if obs is None else obs.copy()
    if apply_flags:
        obs = apply_quality_flags(obs)
    extra = None
    if revised_calendar is not None:
        if obs.duplicated(['station_code', 'timestamp_utc']).any():
            raise ValueError('Duplicate observation station/hour keys')
        audit = obs.assign(day=rain_day(obs.timestamp_utc))
        for column in ('imputed', 'precip_invalid', 'precip_qc_excluded'):
            if column not in audit:
                audit[column] = False
        extra = audit.groupby(['station_code', 'day']).agg(
            imputed_hours=('imputed', 'sum'), invalid_hours=('precip_invalid', 'sum'),
            qc_excluded_hours=('precip_qc_excluded', 'sum'))
    obs = obs.dropna(subset=['precip_mm'])
    obs['day'] = rain_day(obs.timestamp_utc)
    od = obs.groupby(['station_code', 'day']).precip_mm.agg(['size', 'sum'])
    od = od[od['size'] == 24]['sum'].rename('obs_mm').reset_index()
    if revised_calendar is not None:
        calendar = pd.MultiIndex.from_product([st.code.unique(), pd.date_range(first, last, freq='D')],
                                               names=['station_code', 'day'])
        od = od.set_index(['station_code', 'day']).reindex(calendar).reset_index()

    key = ['station_code', 'day']
    p_cols, t_cols = [_col('precipitation', k) for k in LEADS], [_col('temperature_2m', k) for k in LEADS]
    g = fc.groupby(key)
    daily = pd.DataFrame(index=g.size().index if revised_calendar is None else calendar)
    for k, (p, t) in enumerate(zip(p_cols, t_cols)):
        daily[f'rain_lead{k}'] = g[p].sum().where(g[p].count() == 24)
        daily[f'temp_lead{k}_mean'] = g[t].mean().where(g[t].count() == 24)
        daily[f'temp_lead{k}_max'] = g[t].max().where(g[t].count() == 24)
        daily[f'temp_lead{k}_min'] = g[t].min().where(g[t].count() == 24)
    gb = fc.groupby(key + ['block'])
    blocks = gb[p_cols].sum().where(gb[p_cols].count() == 3).unstack('block')
    blocks.columns = [f'rain_lead{p_cols.index(p)}_b{j}' for p, j in blocks.columns]
    daily = daily.join(blocks[[f'rain_lead{k}_b{j}' for k in LEADS for j in range(8)]])
    if revised_calendar is None:
        region = daily[[f'rain_lead{k}' for k in LEADS]].groupby('day').mean().add_suffix('_region')
    else:
        cells = st[['code', 'latitude', 'longitude']].rename(columns={'code': 'station_code'})
        cells['grid_cell'] = grid_cell(cells.latitude, cells.longitude)
        cols = [f'rain_lead{k}' for k in LEADS]
        cell_days = daily[cols].reset_index().merge(cells[['station_code', 'grid_cell']], on='station_code')
        if (cell_days.groupby(['grid_cell', 'day'])[cols].nunique(dropna=False) > 1).any().any():
            raise ValueError('Conflicting forecasts within the same selected grid cell')
        cell_days = cell_days.drop_duplicates(['grid_cell', 'day'])
        group = cell_days.groupby('day')[cols]
        region = group.mean().where(group.count() == cells.grid_cell.nunique()).add_suffix('_region')
        counts = group.count().add_suffix('_region_available_cells')
        region = region.join(counts)
    daily = daily.reset_index().merge(region.reset_index(), on='day', how='left')
    # lead-k mean temperature of the previous day: issued a day before the lead-k run for D, so no newer information
    prev = daily[key + [f'temp_lead{k}_mean' for k in LEADS]].assign(day=lambda d: d.day + pd.Timedelta(days=1))
    daily = daily.merge(prev.rename(columns={f'temp_lead{k}_mean': f'temp_lead{k}_prev_mean' for k in LEADS}), on=key, how='left')

    df = od.merge(daily, on=key, how='inner' if revised_calendar is None else 'left', validate='one_to_one')
    if revised_calendar is None:
        df = df.dropna(subset=[f'rain_lead{k}' for k in LEADS], how='all')     # before the forecast archive starts
    lags = od.set_index(key).obs_mm
    for j in range(1, 8):
        prev = lags.rename(f'obs_mm_d{j}').reset_index().assign(day=lambda d, j=j: d.day + pd.Timedelta(days=j))
        df = df.merge(prev, on=key, how='left')

    st = st[['code', 'latitude', 'longitude', 'altitude', 'telemetria']]
    st = st.rename(columns={'code': 'station_code', 'altitude': 'altitude_m'}).drop_duplicates('station_code')
    st['telemetry'] = (st.pop('telemetria') == 'SIM').astype(int)
    names = obs.drop_duplicates('station_code').set_index('station_code').station_name
    df = df.merge(st, on='station_code', how='left')
    df.insert(1, 'station_name', df.station_code.map(names))
    df['grid_cell'] = grid_cell(df.latitude, df.longitude)
    df['obs_class'] = rain_class(df.obs_mm, 'daily').astype(str)
    df['wet'] = (df.obs_mm >= 1).astype(int)
    if revised_calendar is not None:
        df['obs_class'] = df.obs_class.where(df.obs_mm.notna())
        df['wet'] = df.wet.where(df.obs_mm.notna())
        df = df.merge(extra.reset_index(), on=key, how='left', validate='one_to_one')
        df['imputed_day'] = df.imputed_hours > 0
        df['observed_only'] = df.obs_mm.notna() & ~df.imputed_day
    doy = df.day.dt.day_of_year - 1
    year_len = np.where(df.day.dt.is_leap_year, 366, 365)
    df['doy_sin'], df['doy_cos'] = np.sin(2 * np.pi * doy / year_len), np.cos(2 * np.pi * doy / year_len)
    df['split'] = np.select([df.day >= TEST_START, df.day >= TEST_START - pd.Timedelta(days=GAP_DAYS)], ['test', 'gap'], 'train')

    front = ['station_code', 'station_name', 'grid_cell', 'telemetry', 'day', 'split', 'obs_mm', 'obs_class', 'wet']
    inputs = ([f'rain_lead{k}' for k in LEADS] + [f'rain_lead{k}_region' for k in LEADS]
              + [f'rain_lead{k}_b{j}' for k in LEADS for j in range(8)]
              + [f'temp_lead{k}_{s}' for k in LEADS for s in ('mean', 'max', 'min', 'prev_mean')]
              + [f'obs_mm_d{j}' for j in range(1, 8)] + ['doy_sin', 'doy_cos', 'latitude', 'longitude', 'altitude_m'])
    audit_columns = [] if revised_calendar is None else (
        [f'rain_lead{k}_region_available_cells' for k in LEADS]
        + ['imputed_hours', 'imputed_day', 'observed_only', 'invalid_hours', 'qc_excluded_hours'])
    return df[front + inputs + audit_columns].sort_values(key).reset_index(drop=True)


def load_rain_table(path=RAIN_TABLE):
    return pd.read_csv(path, parse_dates=['day']).copy()     # .copy() consolidates the 133 columns into a few blocks


SEASONS = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
           6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}


def season(days):
    return pd.to_datetime(pd.Series(days)).dt.month.map(SEASONS).to_numpy()


def forecast_features(d, k, include_temperature=True, strict_missing=False):
    """Inputs a lead-k model may use: only runs issued k or more days ahead (leads k..7) and no observations.
    Rain enters as log1p because daily totals are highly skewed."""
    runs = np.log1p(d[[f'rain_lead{j}' for j in range(k, 8)]])
    blocks = d[[f'rain_lead{k}_b{j}' for j in range(8)]]
    wet_blocks = (blocks >= 0.5).sum(axis=1)
    if strict_missing:
        wet_blocks = wet_blocks.where(blocks.notna().all(axis=1))
    values = {
        'log_total': np.log1p(d[f'rain_lead{k}']),
        'log_max3h': np.log1p(blocks.max(axis=1, skipna=not strict_missing)),
        'wet_blocks': wet_blocks,
        'log_region': np.log1p(d[f'rain_lead{k}_region']),
        'runs_mean': runs.mean(axis=1, skipna=not strict_missing),
        'runs_spread': runs.std(axis=1, ddof=0, skipna=not strict_missing)}
    if include_temperature:
        values.update(temp_mean=d[f'temp_lead{k}_mean'],
                      temp_range=d[f'temp_lead{k}_max'] - d[f'temp_lead{k}_mean'])
    values.update(doy_sin=d.doy_sin, doy_cos=d.doy_cos, lat=d.latitude, lon=d.longitude, alt=d.altitude_m)
    return pd.DataFrame(values, index=d.index)


def temperature_features(d, k):
    """Extra forecast-temperature inputs for a lead-k model (notebook 09), from runs k..7 only:
      temp_dtr          daily range, max - min (clear, sunny days have a large range; cloudy, rainy days a small one)
      temp_change       mean minus the previous day's mean at the same lead (a sharp drop often marks a front)
      temp_revision     lead k minus lead k + 1: how the newest run changed the temperature (k <= 6 only)
      temp_runs_spread  spread of the daily mean over runs k..7 (k <= 6 only)
    A missing previous day (the first archive day, or a gap) gives temp_change = 0 (no change known)."""
    out = pd.DataFrame({'temp_dtr': d[f'temp_lead{k}_max'] - d[f'temp_lead{k}_min'],
                        'temp_change': (d[f'temp_lead{k}_mean'] - d[f'temp_lead{k}_prev_mean']).fillna(0.0)}, index=d.index)
    if k < 7:
        out['temp_revision'] = d[f'temp_lead{k}_mean'] - d[f'temp_lead{k + 1}_mean']
        out['temp_runs_spread'] = d[[f'temp_lead{j}_mean' for j in range(k, 8)]].std(axis=1, ddof=0)
    return out


def static_inputs(d, k, include_temperature=True, strict_missing=False):
    """forecast_features plus the raw lead-k forecast in mm: the linear regression's inputs (A2) and the
    SimpleRNN's non-sequence input."""
    return forecast_features(d, k, include_temperature, strict_missing).assign(forecast=d[f'rain_lead{k}'])


def model_inputs(d, k, include_temperature=True, strict_missing=False):
    """The MLP's inputs: static_inputs plus the revision history as columns. Also used by the linear regression
    with the MLP's inputs (A3) and the probability classifier in the backtest, so all see the same information."""
    return pd.concat([static_inputs(d, k, include_temperature, strict_missing), run_history(d, k)], axis=1)


def run_history(d, k):
    """The revision history as separate inputs: log1p of each run's daily total, oldest (lead 7) to lead k."""
    return np.log1p(d[[f'rain_lead{j}' for j in range(7, k - 1, -1)]]).add_prefix('log_')


def run_sequence(d, k, detail=False, include_temperature=True, strict_missing=False):
    """The revision history as a sequence for a recurrent network: array (rows, 8 - k, features), one step per
    run from lead 7 (oldest) to lead k. Each step carries log1p of that run's daily total and its lead / 7;
    with detail=True also the run's 3-hour shape, regional rain and temperature. Only runs k..7 are used."""
    steps = []
    for j in range(7, k - 1, -1):
        f = [np.log1p(d[f'rain_lead{j}'].to_numpy(float)), np.full(len(d), j / 7)]
        if detail:
            blocks = d[[f'rain_lead{j}_b{b}' for b in range(8)]].to_numpy(float)
            maximum = blocks.max(axis=1)
            wet = (blocks >= 0.5).sum(axis=1).astype(float)
            if strict_missing:
                maximum[~np.isfinite(blocks).all(axis=1)] = np.nan
                wet[~np.isfinite(blocks).all(axis=1)] = np.nan
            f += [np.log1p(maximum), wet, np.log1p(d[f'rain_lead{j}_region'].to_numpy(float))]
            if include_temperature:
                f += [d[f'temp_lead{j}_mean'].to_numpy(float),
                      (d[f'temp_lead{j}_max'] - d[f'temp_lead{j}_mean']).to_numpy(float)]
        steps.append(np.column_stack(f))
    return np.stack(steps, axis=1)


def linear_residual(X, resid, train):
    """Least-squares fit of the residual on X (plus intercept) using `train` rows; returns predictions for all rows."""
    X1 = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    beta, *_ = np.linalg.lstsq(X1[train], np.asarray(resid, float)[train], rcond=None)
    return X1 @ beta


def amount_baselines(d, k, train, include_temperature=True, strict_missing=False):
    """Corrected daily rain (mm, floored at 0) from the three baselines for lead k, fitted on `train` rows:
    A0 raw forecast, A1 mean-bias correction by season, A2 linear regression on the residual."""
    f = d[f'rain_lead{k}'].to_numpy(float)
    resid = d.obs_mm.to_numpy(float) - f
    seasons = season(d.day)
    mean_bias = pd.Series(resid[train]).groupby(seasons[train]).mean()
    X = static_inputs(d, k, include_temperature, strict_missing)
    return {'A0 raw forecast': f,
            'A1 mean-bias correction (lead × season)': np.clip(f + pd.Series(seasons).map(mean_bias).to_numpy(), 0, None),
            'A2 linear regression on the residual': np.clip(f + linear_residual(X, resid, train), 0, None)}


# ---------------------------------------------------------------------------------------------- scoring
def amount_scores(obs_mm, pred_mm):
    """Daily amounts in mm. Signed error is observed - forecast
    (positive = the forecast had too little rain)."""
    o, p = np.asarray(obs_mm, float), np.asarray(pred_mm, float)
    ok = ~(np.isnan(o) | np.isnan(p))
    e = o[ok] - p[ok]
    return {'days': int(ok.sum()), 'mean error (obs - fc)': e.mean(), 'MAE': np.abs(e).mean(), 'RMSE': np.sqrt((e ** 2).mean())}


def decision_scores(accept, observed, threshold):
    """Dry-weather decisions. `accept` marks the days (or windows) an operation was planned
    for; a day is usable if `observed` rain is below `threshold`. Returns the two error types:
    rain-affected accepted days and usable days excluded."""
    accept = np.asarray(accept, bool)
    usable = np.asarray(observed, float) < threshold
    hit, missed = int((accept & ~usable).sum()), int((~accept & usable).sum())
    return {'days': len(accept), 'accepted': int(accept.sum()), 'rain-affected accepted': hit, 'usable excluded': missed,
            '% accepted': 100 * accept.mean(),
            '% of accepted that were rain-affected': 100 * hit / max(int(accept.sum()), 1),
            '% of usable days excluded': 100 * missed / max(int(usable.sum()), 1)}


SEEPS_DRY = 0.2      # mm/day: SEEPS's dry category (Rodwell et al. 2010)


def seeps_climate(station, season_, observed, min_wet=5):
    """SEEPS climatology per station x season from (training) observations: p1 = share of dry days (<= 0.2 mm) and
    t2 = the 2/3 quantile of wet days, which splits wet days into 'light' and 'heavy' in the ratio 2 : 1."""
    d = pd.DataFrame({'station_code': np.asarray(station), 'season': np.asarray(season_), 'obs': np.asarray(observed, float)})
    wet = d[d.obs > SEEPS_DRY]
    out = pd.DataFrame({'p1': d.groupby(['station_code', 'season']).obs.apply(lambda x: (x <= SEEPS_DRY).mean()),
                        't2': wet.groupby(['station_code', 'season']).obs.quantile(2 / 3),
                        'wet days': wet.groupby(['station_code', 'season']).size()})
    out.loc[out['wet days'].fillna(0) < min_wet, 't2'] = np.nan
    return out


def seeps(observed, forecast, p1, t2):
    """Stable Equitable Error in Probability Space (Rodwell et al. 2010), one value per row; 0 = perfect, lower is
    better, and a forecast with no skill scores about 1. Categories: dry (<= 0.2 mm), light (<= t2), heavy (> t2).
    NaN where the climate is too dry or too wet for the score (p1 outside 0.10-0.85) or t2 is unknown."""
    o, f = np.asarray(observed, float), np.asarray(forecast, float)
    p1, t2 = np.asarray(p1, float), np.asarray(t2, float)
    co, cf = (np.where(x <= SEEPS_DRY, 0, np.where(x <= t2, 1, 2)) for x in (o, f))
    with np.errstate(divide='ignore', invalid='ignore'):
        penalty = {(0, 1): 1 / (1 - p1), (0, 2): 4 / (1 - p1), (1, 0): 1 / p1, (1, 2): 3 / (1 - p1),   # (forecast, observed)
                   (2, 0): 1 / p1 + 3 / (2 + p1), (2, 1): 3 / (2 + p1)}
    score = np.zeros(len(o))
    for (fc, ob), pen in penalty.items():
        hit = (cf == fc) & (co == ob)
        score[hit] = 0.5 * pen[hit]
    score[~((p1 >= 0.10) & (p1 <= 0.85)) | np.isnan(t2)] = np.nan
    return score


def category_scores(obs_class, pred_class):
    """Scores for ordered rain classes (DAILY_LABELS). For each wet threshold (>= light, >= heavy,
    >= very_heavy): POD, FAR, ETS and frequency bias of 'at least this class'. Plus accuracy and
    macro-F1 over the four classes (each class weighs the same, so always-dry scores badly)."""
    order = {c: i for i, c in enumerate(DAILY_LABELS)}
    o = pd.Series(obs_class).astype(str).map(order).to_numpy()
    f = pd.Series(pred_class).astype(str).map(order).to_numpy()
    ok = ~(np.isnan(o) | np.isnan(f))
    o, f = o[ok], f[ok]
    out = {'days': int(ok.sum()), 'accuracy': float((o == f).mean())}
    for i, name in enumerate(DAILY_LABELS[1:], start=1):
        obs_yes, fc_yes = o >= i, f >= i
        h, m, fa = (obs_yes & fc_yes).sum(), (obs_yes & ~fc_yes).sum(), (~obs_yes & fc_yes).sum()
        rand = (h + m) * (h + fa) / len(o)
        out[f'POD >= {name}'] = h / (h + m) if h + m else np.nan
        out[f'FAR >= {name}'] = fa / (h + fa) if h + fa else np.nan
        out[f'ETS >= {name}'] = (h - rand) / (h + m + fa - rand) if h + m + fa - rand else np.nan
        out[f'bias >= {name}'] = (h + fa) / (h + m) if h + m else np.nan
    f1 = []
    for i in range(len(DAILY_LABELS)):
        tp, fp, fn = ((o == i) & (f == i)).sum(), ((o != i) & (f == i)).sum(), ((o == i) & (f != i)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan)
    out['macro-F1'] = float(np.nanmean(f1))
    return out


def classes_from_exceedance(scores_by_threshold, cutoffs):
    """Turn 'at least light / heavy / very_heavy' scores (amounts or probabilities, one array per class
    in THRESHOLDS order) into classes; a higher class needs every lower one too."""
    level = np.zeros(len(scores_by_threshold[0]), dtype=int)
    above = np.ones(len(level), dtype=bool)
    for i, (s, c) in enumerate(zip(scores_by_threshold, cutoffs), start=1):
        above &= np.asarray(s) >= c
        level[above] = i
    return np.array(DAILY_LABELS, dtype=object)[level]


def matching_cutoff(score, observed_rate):
    """Cut-off on `score` above which the share of days equals `observed_rate` (frequency matching)."""
    return float(np.quantile(np.asarray(score, float), 1 - observed_rate))


# ---------------------------------------------------------------------------------------------- logistic regression
def fit_logistic(X, y, l2=1.0, iterations=50):
    """Binary logistic regression by Newton's method (IRLS) with an L2 penalty (intercept not penalised).
    X: standardised features without intercept. Returns coefficients with the intercept first."""
    X1 = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X1.shape[1])
    pen = np.full(X1.shape[1], l2)
    pen[0] = 0
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(X1 @ beta, -30, 30)))
        grad = X1.T @ (p - y) + pen * beta
        hess = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def predict_logistic(beta, X):
    return 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(X)), X]) @ beta, -30, 30)))


def run():
    df = build_rain_table()
    RAIN_TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAIN_TABLE, index=False, compression={'method': 'gzip', 'mtime': 0})
    print(f'{len(df):,} station-days at {df.station_code.nunique()} stations '
          f'({df.grid_cell.nunique()} grid cells), {df.shape[1]} columns -> {RAIN_TABLE}')
    print(pd.crosstab(df.obs_class, df.split, margins=True).reindex(DAILY_LABELS + ['All']).to_string())


if __name__ == '__main__':
    run()
