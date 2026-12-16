"""Clean the downloaded ECMWF IFS 0.25 forecast checkpoints.

Reads data/open_meteo/forecast/ecmwf_ifs025/*.csv (never modified) and writes:
  data/interim/ecmwf_ifs025/<uid>.csv           one cleaned file per station
  data/interim/ecmwf_ifs025_all_stations.csv.gz all stations in one long table
  data/interim/ecmwf_ifs025_cleaning_report.json what was filled, per station

Cleaning rules (user decisions, 2026-12-08):
  * Keep the full period 2024-01-01 .. 2026-09-30. Hours before a column's first
    archived value (the archive starts 2024-02-02 22:00, one day later per lead)
    stay blank.
  * Interior gaps in a lead >= 1 column are filled from the neighbouring leads
    (mean of lead k-1 and k+1 where available, never from lead 0), rounded to the
    source resolution of 0.1. Each filled column gets a boolean `<column>_filled`.
  * Lead 0 is never filled: lead 1 is a different forecast run.
  * Nothing is clipped, dropped or interpolated in time.

Usage:  python scripts/clean_ecmwf.py
"""
import json
import re

import pandas as pd

from dlnn.paths import ECMWF_CLEAN_DIR as OUT_DIR
from dlnn.paths import ECMWF_COMBINED as COMBINED
from dlnn.paths import ECMWF_REPORT as REPORT
from dlnn.paths import OPEN_METEO_FORECAST, ROOT

MODEL = 'ecmwf_ifs025'
SOURCE = OPEN_METEO_FORECAST / MODEL
VARIABLES = ('precipitation', 'temperature_2m')
STATION_FIELDS = {'uid': 'station_uid', 'code': 'station_code', 'name': 'station_name',
                  'latitude': 'latitude', 'longitude': 'longitude', 'altitude': 'altitude_m'}


def lead_column(variable, lead):
    return variable if lead == 0 else f'{variable}_previous_day{lead}'


def leads_of(columns, variable):
    leads = []
    for c in columns:
        if c == variable:
            leads.append(0)
        m = re.fullmatch(rf'{variable}_previous_day(\d+)', c)
        if m:
            leads.append(int(m.group(1)))
    return sorted(leads)


def clean_station(df):
    """Return the cleaned frame and {column: hours filled}."""
    filled = {}
    for variable in VARIABLES:
        leads = leads_of(df.columns, variable)
        original = df[[lead_column(variable, k) for k in leads]].copy()
        for k in leads:
            if k == 0:
                continue
            col = lead_column(variable, k)
            first_valid = original[col].first_valid_index()
            if first_valid is None:
                continue
            gap = original[col].isna() & (df.index > first_valid)
            if not gap.any():
                continue
            neighbours = [lead_column(variable, j) for j in (k - 1, k + 1) if j >= 1 and j in leads]
            estimate = original[neighbours].mean(axis=1).round(1)  # mean of the available neighbours
            mask = gap & estimate.notna()
            if mask.any():
                df.loc[mask, col] = estimate[mask]
                df[f'{col}_filled'] = mask
                filled[col] = int(mask.sum())
    return df, filled


def run():
    files = sorted(SOURCE.glob('*.csv'))
    if not files:
        raise SystemExit(f'No CSV files found in {SOURCE}.')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report, combined = {}, []
    for path in files:
        meta = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        df = pd.read_csv(path)
        df, filled = clean_station(df)
        df.to_csv(OUT_DIR / path.name, index=False)

        station = meta['station']
        long = df.copy()
        for key, name in reversed(list(STATION_FIELDS.items())):
            long.insert(0, name, station[key])
        combined.append(long)
        remaining = {c: int(n) for c, n in df[[c for c in df.columns if c != 'timestamp_utc'
                                               and not c.endswith('_filled')]].isna().sum().items()}
        report[station['uid']] = {'code': station['code'], 'name': station['name'],
                                  'hours_filled': filled, 'hours_still_blank': remaining}

    all_stations = pd.concat(combined, ignore_index=True)
    flag_cols = [c for c in all_stations.columns if c.endswith('_filled')]
    all_stations[flag_cols] = all_stations[flag_cols].fillna(False).astype(bool)
    all_stations.to_csv(COMBINED, index=False, compression={'method': 'gzip', 'mtime': 0})  # mtime 0: same data, same bytes
    REPORT.write_text(json.dumps({'model': MODEL, 'source': SOURCE.relative_to(ROOT).as_posix(), 'stations': len(files),
                                  'rows_per_station': len(df), 'per_station': report},
                                 indent=1, ensure_ascii=False), encoding='utf-8')
    total = {}
    for r in report.values():
        for c, n in r['hours_filled'].items():
            total[c] = total.get(c, 0) + n
    print(f'Cleaned {len(files)} stations -> {OUT_DIR}/ and {COMBINED}')
    print('Hours filled (all stations):', total or 'none')
    print(f'Report: {REPORT}')


if __name__ == '__main__':
    run()
