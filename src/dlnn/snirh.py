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

import pandas as pd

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


def run():
    data = load_snirh()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False, compression={'method': 'gzip', 'mtime': 0})  # mtime 0: same data, same bytes
    print(f'{len(data):,} station-hours from {data.station_code.nunique()} stations -> {OUTPUT}')


if __name__ == '__main__':
    run()
