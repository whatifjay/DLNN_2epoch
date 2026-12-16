"""Parse the raw SNIRH exports into one tidy hourly table.

Reads data/raw/snirh/CCDR-ALENTEJO/<period>/<year>/*.csv (never modified)
and returns/writes one row per station and hour with:
  station_code, station_name, timestamp_utc, precip_mm, temp_c,
  precip_flag, temp_flag
SNIRH timestamps are fixed GMT+0/UTC (user confirmed), so no timezone
conversion is applied. Blank cells stay missing; nothing is filled.

Usage:  python scripts/parse_snirh.py
writes data/interim/snirh_hourly.csv.gz
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dlnn.features import rain_day
from dlnn.paths import QUALITY_FLAGS
from dlnn.paths import SNIRH_ALENTEJO as SOURCE
from dlnn.paths import SNIRH_HOURLY as OUTPUT

COLUMNS = {'Precipitação horária (mm)': 'precip_mm', 'Temperatura do ar horária (°C)': 'temp_c'}
DATE = re.compile(r'\d\d/\d\d/\d{4} \d\d:\d\d')


def parse_file(path):
    """One SNIRH export (one station, one year) -> tidy DataFrame."""
    lines = path.read_bytes().decode('latin-1').splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith('DATA,'))
    # e.g. "DATA,ROSÁRIO (CAPELINS) (22M/03UG),,..." -> the code is the LAST bracket
    station = re.match(r'(.*) \(([^()]+)\)$', lines[head].split(',')[1].strip())
    header = lines[head + 1].split(',')
    rows = [line.split(',') for line in lines[head + 2:] if DATE.match(line)]
    frame = {'timestamp_utc': pd.to_datetime([r[0] for r in rows], format='%d/%m/%Y %H:%M')}
    for source_name, name in COLUMNS.items():
        if source_name in header:
            i = header.index(source_name)  # the value column is followed by its FLAG column
            frame[name] = pd.to_numeric(pd.Series([r[i] if len(r) > i else '' for r in rows]).str.strip(),
                                        errors='coerce').values
            frame[name.split('_')[0] + '_flag'] = [r[i + 1].strip() if len(r) > i + 1 else '' for r in rows]
        else:
            frame[name] = float('nan')
            frame[name.split('_')[0] + '_flag'] = ''
    df = pd.DataFrame(frame)
    df.insert(0, 'station_name', station.group(1).strip())
    df.insert(0, 'station_code', station.group(2).strip())
    return df


def load_snirh(source=SOURCE):
    # <period>/<year>/<file>.csv; a later download (newer period folder) wins for hours present in both,
    # so values SNIRH revised or published late replace the older copy.
    files = sorted(Path(source).glob('*/*/*.csv'))
    parts = [parse_file(p).assign(_period=p.parent.parent.name) for p in files]
    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=['precip_mm', 'temp_c'], how='all')  # hours with no hourly observation at all
    df = (df.sort_values(['station_code', 'timestamp_utc', '_period'], kind='stable')
            .drop_duplicates(['station_code', 'timestamp_utc'], keep='last')
            .drop(columns='_period')
            .reset_index(drop=True))
    for flag in ('precip_flag', 'temp_flag'):
        df[flag] = df[flag].replace('', pd.NA)
    return df


def apply_quality_flags(obs, flags_path=QUALITY_FLAGS, severities=('exclude',)):
    """Set flagged observations to NaN (rows are kept). Flags come from notebooks/02_outliers.ipynb."""
    flags = pd.read_csv(flags_path, parse_dates=['start', 'end'])
    obs = obs.copy()
    for r in flags[flags.severity.isin(severities)].itertuples():
        m = (obs.station_code == r.station_code) & obs.timestamp_utc.between(r.start, r.end)
        if r.variable in ('precip_mm', 'all'):
            obs.loc[m, 'precip_mm'] = float('nan')
        if r.variable in ('temp_c', 'all'):
            obs.loc[m, 'temp_c'] = float('nan')
    return obs


def observation_calendar(obs, station_codes, first_day, last_day, flags_path=QUALITY_FLAGS):
    """Full UTC end-of-hour calendar, retaining raw values and reasons a rain hour is missing.

    Only original NaNs outside invalid/quality-excluded hours are eligible for later imputation.
    Exclusion intervals also mark absent source rows; review flags retain their observations.
    """
    obs = obs.copy()
    obs['timestamp_utc'] = pd.to_datetime(obs.timestamp_utc)
    if obs.timestamp_utc.dt.tz is not None:
        raise ValueError('Observation timestamps must be naive UTC, as in the SNIRH source.')
    if obs.timestamp_utc.isna().any() or obs.timestamp_utc.ne(obs.timestamp_utc.dt.floor('h')).any():
        raise ValueError('Observation timestamps must be distinct whole UTC hours, without NaT.')
    if obs.duplicated(['station_code', 'timestamp_utc']).any():
        raise ValueError('Duplicate station/timestamp observations; resolve source provenance first.')
    first, last = pd.Timestamp(first_day), pd.Timestamp(last_day)
    if first != first.normalize() or last != last.normalize() or first > last:
        raise ValueError('first_day and last_day must be ordered UTC calendar dates.')
    hours = pd.date_range(first + pd.Timedelta(hours=1), last + pd.Timedelta(days=1), freq='h')
    index = pd.MultiIndex.from_product([pd.Index(station_codes).unique(), hours],
                                      names=['station_code', 'timestamp_utc'])
    source = obs.set_index(['station_code', 'timestamp_utc'])
    out = source.reindex(index).reset_index()
    if 'station_name' not in out:
        out['station_name'] = pd.NA
    else:
        names = obs.dropna(subset=['station_name']).drop_duplicates('station_code').set_index('station_code').station_name
        out['station_name'] = out.station_name.fillna(out.station_code.map(names))
    out['source_present'] = index.isin(source.index)
    out['day'] = rain_day(out.timestamp_utc)
    out['raw_precip_mm'], out['raw_temp_c'] = out.precip_mm.copy(), out.temp_c.copy()
    rain = out.raw_precip_mm.to_numpy(dtype=float, na_value=np.nan)
    out['precip_invalid'] = out.raw_precip_mm.notna() & ((rain < 0) | ~np.isfinite(rain))
    out.loc[out.precip_invalid, 'precip_mm'] = np.nan
    out['precip_qc_excluded'] = False
    flags = pd.read_csv(flags_path, parse_dates=['start', 'end'])
    for r in flags[flags.severity == 'exclude'].itertuples():
        mask = (out.station_code == r.station_code) & out.timestamp_utc.between(r.start, r.end)
        if r.variable in ('precip_mm', 'all'):
            out.loc[mask, 'precip_qc_excluded'] = True
            out.loc[mask, 'precip_mm'] = np.nan
        if r.variable in ('temp_c', 'all'):
            out.loc[mask, 'temp_c'] = np.nan
    out['eligible_missing'] = out.raw_precip_mm.isna() & ~out.precip_invalid & ~out.precip_qc_excluded
    return out


def impute_dry_hours(rain, eligible_missing, context_hours=3, max_missing=1, require_dry_day=True):
    """Fill eligible NaN groups surrounded by observed zeros, for one station's complete hourly calendar.

    Eligible NaNs at most `context_hours` apart join transitively. Every decision uses the original
    observations; filled values never provide context. Results retain the input index, order and name.
    """
    if not isinstance(rain.index, pd.DatetimeIndex) or rain.index.has_duplicates or rain.index.hasnans:
        raise ValueError('rain must have a unique hourly DatetimeIndex without NaT.')
    if not rain.index.equals(rain.index.floor('h')):
        raise ValueError('rain timestamps must fall on whole UTC hours.')
    for name, value in (('context_hours', context_hours), ('max_missing', max_missing)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer.')
    order = np.argsort(rain.index.asi8)
    ordered = rain.iloc[order]
    if len(ordered) > 1 and not ((ordered.index[1:] - ordered.index[:-1]) == pd.Timedelta(hours=1)).all():
        raise ValueError('rain must contain every hour of its calendar, including missing observations.')
    if len(eligible_missing) != len(rain):
        raise ValueError('eligible_missing must match the rain calendar.')
    eligible = pd.Series(eligible_missing, index=rain.index)
    if eligible.isna().any() or not eligible.isin([True, False]).all():
        raise ValueError('eligible_missing must be a complete boolean mask on the rain calendar.')
    values = ordered.to_numpy(dtype=float, na_value=np.nan)
    eligible = eligible.iloc[order].to_numpy(bool)
    if np.any(eligible & ~np.isnan(values)):
        raise ValueError('Only original NaN observations can be eligible for imputation.')
    positions = np.flatnonzero(eligible)
    groups = np.split(positions, np.flatnonzero(np.diff(positions) > context_hours) + 1)
    days = rain_day(pd.Series(ordered.index)).to_numpy()
    nonzero_days = np.unique(days[~np.isnan(values) & (values != 0)])
    filled = rain.copy()
    imputed = pd.Series(False, index=rain.index, name=rain.name)
    for group in groups:
        if not len(group) or len(group) > max_missing:
            continue
        first, stop = group[0] - context_hours, group[-1] + context_hours + 1
        if first < 0 or stop > len(values):
            continue
        zero_context = values[first:stop] == 0
        zero_context[group - first] = True  # only this group's original eligible NaNs may be absent
        if not zero_context.all() or (require_dry_day and np.isin(days[group], nonzero_days).any()):
            continue
        filled.iloc[order[group]] = 0.0
        imputed.iloc[order[group]] = True
    return filled, imputed


def run():
    data = load_snirh()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False, compression={'method': 'gzip', 'mtime': 0})  # mtime 0: same data, same bytes
    print(f'{len(data):,} station-hours from {data.station_code.nunique()} stations -> {OUTPUT}')


if __name__ == '__main__':
    run()
