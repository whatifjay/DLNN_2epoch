"""Daily wind inputs for the model table, aggregated exactly like the temperature inputs in dlnn.rain.

For each station, observation day D (end-of-hour UTC: midnight closes the preceding day) and lead k:
  wind_lead{k}_mean, wind_lead{k}_max  = mean and maximum of the 24 hourly lead-k forecast wind speeds (m/s),
  set only when all 24 hours are present.

Usage, from the final_submission folder:  python scripts/wind_seeds/build_wind.py FORECAST_DIR OUTPUT_CSV
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from dlnn.features import rain_day  # noqa: E402

LEADS = range(8)


def column(k):
    return 'wind_speed_10m' if k == 0 else f'wind_speed_10m_previous_day{k}'


def main(forecast_dir, output_csv):
    frames = []
    for meta in sorted(forecast_dir.glob('*.metadata.json')):
        station = json.loads(meta.read_text(encoding='utf-8'))['station']
        frame = pd.read_csv(meta.with_name(meta.name.replace('.metadata.json', '.csv')), parse_dates=['timestamp_utc'])
        frames.append(frame.assign(station_code=station['code']))
    fc = pd.concat(frames, ignore_index=True)
    assert not fc.duplicated(['station_code', 'timestamp_utc']).any()
    fc['day'] = rain_day(fc.timestamp_utc)
    g = fc.groupby(['station_code', 'day'])
    daily = pd.DataFrame(index=g.size().index)
    for k in LEADS:
        c = column(k)
        complete = g[c].count() == 24
        daily[f'wind_lead{k}_mean'] = g[c].mean().where(complete)
        daily[f'wind_lead{k}_max'] = g[c].max().where(complete)
    daily = daily.reset_index()

    model = pd.read_csv(ROOT / 'data/processed/rain_model.csv.gz', usecols=['sample_id', 'station_code', 'day', 'grid_cell'],
                        parse_dates=['day'])
    merged = model.merge(daily, on=['station_code', 'day'], how='left', validate='one_to_one')
    wind_cols = [c for c in merged if c.startswith('wind_lead') and not c.startswith('wind_lead0')]
    missing = merged[wind_cols].isna().sum()
    print(f'Model rows: {len(merged):,}. Missing wind values at leads 1-7: {int(missing.sum())}')
    if missing.any():
        print(missing[missing > 0].to_string())
    # Stations sharing a grid cell must receive identical forecasts.
    shared = merged.groupby(['grid_cell', 'day'])[wind_cols].nunique().gt(1).any(axis=1)
    print(f'Grid-cell days with conflicting wind between stations: {int(shared.sum())}')
    merged.drop(columns='grid_cell').to_csv(output_csv, index=False)
    print(merged[[f'wind_lead{k}_{s}' for k in (1, 3, 7) for s in ('mean', 'max')]].describe().round(2).to_string())


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
