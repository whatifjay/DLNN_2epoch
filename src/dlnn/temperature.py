"""Model-ready table for hourly temperature correction, plus the metrics used to score it.

One row per station and observation hour T (SNIRH stamp, UTC) at the forecast stations that measure
temperature. Built from data/interim (never the raw files) and the exclude quality flags:

  target            temp_c                       SNIRH hourly mean over the hour ending at T
  inputs            temp_lead{k}_tm1             ECMWF lead-k 2 m temperature valid at T-1 (best single match)
                    temp_lead{k}_t               ... valid at T (the T-1/T average fits SNIRH's hourly mean best)
                    precip_lead{k}               ECMWF lead-k rain in the hour ending at T (same stamp as SNIRH)
                    hour_sin/cos, doy_sin/cos    time of day and season of T
                    latitude, longitude, altitude_m
  grouping          station_code, grid_cell      grid_cell = ECMWF 0.25 deg cell; hold out whole cells, not stations
  split             'train' Feb 2024 - Sep 2025, 'test' Oct 2025 - Sep 2026 (last 12 months, every season once)

Lead k is the run issued k days before the valid time; lead 0 is the same-day run (close to a nowcast).
Gap-filled forecast values (dlnn.ecmwf) are blanked, so every input is a real forecast.

Usage:  python scripts/build_temperature_table.py   -> data/processed/temperature_hourly.csv.gz
"""
import numpy as np
import pandas as pd

from dlnn.paths import ECMWF_COMBINED, SNIRH_HOURLY, TEMPERATURE_TABLE
from dlnn.snirh import apply_quality_flags

LEADS = range(8)
TEST_START = pd.Timestamp('2025-10-01 00:00')
END = pd.Timestamp('2026-09-30 23:00')
TEMP_TM1 = [f'temp_lead{k}_tm1' for k in LEADS]
TEMP_T = [f'temp_lead{k}_t' for k in LEADS]
PRECIP = [f'precip_lead{k}' for k in LEADS]
TIME_FEATURES = ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
STATIC_FEATURES = ['latitude', 'longitude', 'altitude_m']


def _col(var, k):
    return var if k == 0 else f'{var}_previous_day{k}'


def grid_cell(lat, lon):
    """ECMWF IFS 0.25 deg grid cell of a point (nearest grid node), e.g. '38.50_-7.75'."""
    return [f'{a:.2f}_{b:.2f}' for a, b in zip(np.round(np.asarray(lat) * 4) / 4, np.round(np.asarray(lon) * 4) / 4)]


def build_temperature_table():
    fc = pd.read_csv(ECMWF_COMBINED, parse_dates=['timestamp_utc'])
    for flag in [c for c in fc.columns if c.endswith('_filled')]:
        fc.loc[fc[flag], flag.removesuffix('_filled')] = np.nan
    obs = pd.read_csv(SNIRH_HOURLY, parse_dates=['timestamp_utc'])
    obs = apply_quality_flags(obs)
    obs = obs[obs.station_code.isin(fc.station_code.unique()) & (obs.timestamp_utc <= END)].dropna(subset=['temp_c'])

    key = ['station_code', 'timestamp_utc']
    t_cols = {_col('temperature_2m', k): k for k in LEADS}
    at_t = fc[key + list(t_cols)].rename(columns={c: f'temp_lead{k}_t' for c, k in t_cols.items()})
    at_tm1 = (fc[key + list(t_cols)].assign(timestamp_utc=lambda d: d.timestamp_utc + pd.Timedelta('1h'))
                .rename(columns={c: f'temp_lead{k}_tm1' for c, k in t_cols.items()}))
    p_cols = {_col('precipitation', k): f'precip_lead{k}' for k in LEADS}
    rain = fc[key + list(p_cols)].rename(columns=p_cols)
    static = fc.drop_duplicates('station_code')[['station_code'] + STATIC_FEATURES]

    df = (obs[key + ['station_name', 'temp_c']]
          .merge(at_tm1, on=key, how='inner').merge(at_t, on=key, how='inner').merge(rain, on=key, how='left')
          .merge(static, on='station_code', how='left'))
    df = df.dropna(subset=TEMP_TM1 + TEMP_T, how='all')                  # before the forecast archive starts
    df['grid_cell'] = grid_cell(df.latitude, df.longitude)
    ts = df.timestamp_utc
    hour = ts.dt.hour + ts.dt.minute / 60
    doy = ts.dt.dayofyear - 1 + hour / 24
    year_len = np.where(ts.dt.is_leap_year, 366, 365)
    df['hour_sin'], df['hour_cos'] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df['doy_sin'], df['doy_cos'] = np.sin(2 * np.pi * doy / year_len), np.cos(2 * np.pi * doy / year_len)
    df['split'] = np.where(ts >= TEST_START, 'test', 'train')
    cols = (['station_code', 'station_name', 'grid_cell', 'timestamp_utc', 'split', 'temp_c'] + TEMP_TM1 + TEMP_T + PRECIP
            + TIME_FEATURES + STATIC_FEATURES)
    return df[cols].sort_values(key).reset_index(drop=True)


def load_temperature_table(path=TEMPERATURE_TABLE):
    return pd.read_csv(path, parse_dates=['timestamp_utc'])


def scores(y_true, y_pred):
    """MAE, RMSE, bias (prediction - observation) and number of hours, ignoring missing pairs."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    e = y_pred[ok] - y_true[ok]
    return {'MAE': np.abs(e).mean(), 'RMSE': np.sqrt((e ** 2).mean()), 'bias': e.mean(), 'hours': int(ok.sum())}


def run():
    df = build_temperature_table()
    TEMPERATURE_TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TEMPERATURE_TABLE, index=False, compression={'method': 'gzip', 'mtime': 0})
    print(f'{len(df):,} station-hours at {df.station_code.nunique()} stations '
          f'({df.grid_cell.nunique()} grid cells) -> {TEMPERATURE_TABLE}')
    print(df.groupby('split').agg(hours=('temp_c', 'size'), stations=('station_code', 'nunique'),
                                  first=('timestamp_utc', 'min'), last=('timestamp_utc', 'max')).to_string())


if __name__ == '__main__':
    run()
