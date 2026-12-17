"""Download ECMWF IFS 0.25° forecast wind speed (10 m) for the nine model stations from Open-Meteo Previous Runs.

Each request repeats the original rain/temperature request recorded in the station's metadata file
(same endpoint, coordinates, elevation, dates, model, time zone, units and land-cell selection); only the
hourly variable list changes to wind_speed_10m and wind_speed_10m_previous_day1..7.

Usage, from the final_submission folder:
  python scripts/download_open_meteo_wind.py data/open_meteo/forecast_wind/ecmwf_ifs025 [STATION_UID ...]
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/open_meteo/forecast/ecmwf_ifs025'
VARIABLES = ['wind_speed_10m'] + [f'wind_speed_10m_previous_day{k}' for k in range(1, 8)]


def download(meta_path, output):
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    original = meta['requests'][0]
    query = dict(original['query'], hourly=','.join(VARIABLES))
    response = requests.get(original['endpoint'], params=query, timeout=180,
                            headers={'User-Agent': 'agrorain-coursework/1.0'})
    response.raise_for_status()
    body = response.json()
    hourly = body['hourly']
    frame = pd.DataFrame({'timestamp_utc': pd.to_datetime(hourly['time'])} | {v: hourly[v] for v in VARIABLES})
    uid = meta['station']['uid']
    csv = output / f'{uid}.csv'
    frame.to_csv(csv, index=False, date_format='%Y-%m-%d %H:%M:%S')
    record = {
        'station': {k: meta['station'][k] for k in ('uid', 'code', 'name', 'latitude', 'longitude')},
        'endpoint': original['endpoint'], 'query': query, 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
        'response_latitude': body.get('latitude'), 'response_longitude': body.get('longitude'),
        'response_elevation': body.get('elevation'), 'units': body.get('hourly_units'),
        'original_rain_request_latitude': original.get('response', {}).get('latitude') if isinstance(original.get('response'), dict) else None,
        'csv_sha256': hashlib.sha256(csv.read_bytes()).hexdigest(), 'rows': len(frame),
    }
    (output / f'{uid}.metadata.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return meta['station']['code'], frame


def main(output, uids):
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(SOURCE.glob('*.metadata.json'))
    if uids:
        paths = [p for p in paths if p.name.split('.')[0] in uids]
    for path in paths:
        code, frame = download(path, output)
        start = frame.timestamp_utc.min()
        coverage = ' '.join(f'L{k}:{frame[v].notna().mean():.1%}' for k, v in enumerate(VARIABLES))
        first = {k: frame.loc[frame[v].notna(), 'timestamp_utc'].min() for k, v in enumerate(VARIABLES)}
        print(f'{code:9} rows {len(frame)} from {start:%Y-%m-%d} | non-missing {coverage} | '
              f'first value lead7 {first[7]:%Y-%m-%d %H:%M}', flush=True)
        time.sleep(2)


if __name__ == '__main__':
    main(Path(sys.argv[1]), set(sys.argv[2:]))
