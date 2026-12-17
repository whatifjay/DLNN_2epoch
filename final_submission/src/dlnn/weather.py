"""Forecast temperature and wind inputs added to the rainfall features of the final models.

For a lead-k model and observation day D, the four extra inputs come from the same lead-k ECMWF run as the
rain forecast, so they carry no information newer than the forecast being corrected:
  temp_mean   daily mean 2 m temperature (degrees C)        temp_range  daily maximum minus mean
  wind_mean   daily mean 10 m wind speed (m/s)              wind_range  daily maximum minus mean
Daily values use the same end-of-hour UTC day as the rain targets and need all 24 hourly values.
"""
import json
from pathlib import Path

import pandas as pd

from dlnn.features import rain_day

EXTRA_INPUTS = ['temp_mean', 'temp_range', 'wind_mean', 'wind_range']
WIND_LEADS = range(8)


def _wind_column(k):
    return 'wind_speed_10m' if k == 0 else f'wind_speed_10m_previous_day{k}'


def build_wind_table(forecast_dir, model_table):
    """Daily lead-0..7 wind mean and maximum for every row of the model table, from the station wind CSVs."""
    frames = []
    for meta in sorted(Path(forecast_dir).glob('*.metadata.json')):
        station = json.loads(meta.read_text(encoding='utf-8'))['station']
        frame = pd.read_csv(meta.with_name(meta.name.replace('.metadata.json', '.csv')), parse_dates=['timestamp_utc'])
        frames.append(frame.assign(station_code=station['code']))
    fc = pd.concat(frames, ignore_index=True)
    if fc.duplicated(['station_code', 'timestamp_utc']).any():
        raise ValueError('Duplicate wind forecast station/hour keys')
    fc['day'] = rain_day(fc.timestamp_utc)
    g = fc.groupby(['station_code', 'day'])
    daily = pd.DataFrame(index=g.size().index)
    for k in WIND_LEADS:
        column = _wind_column(k)
        complete = g[column].count() == 24
        daily[f'wind_lead{k}_mean'] = g[column].mean().where(complete)
        daily[f'wind_lead{k}_max'] = g[column].max().where(complete)
    keys = model_table[['sample_id', 'station_code', 'day']]
    table = keys.merge(daily.reset_index(), on=['station_code', 'day'], how='left', validate='one_to_one')
    return table


def attach_wind(data, wind):
    """Add the wind columns to the model table, row for row."""
    merged = data.merge(wind.drop(columns=['station_code', 'day']), on='sample_id', how='left', validate='one_to_one')
    assert len(merged) == len(data) and (merged.sample_id.to_numpy() == data.sample_id.to_numpy()).all()
    return merged


WEATHER_GROUPS = ('temperature', 'wind')


def extra_inputs(data, lead, groups=WEATHER_GROUPS):
    """Lead-k weather inputs, in the fixed order temperature then wind, for the chosen groups."""
    columns = {}
    if 'temperature' in groups:
        temp = data[f'temp_lead{lead}_mean']
        columns.update(temp_mean=temp, temp_range=data[f'temp_lead{lead}_max'] - temp)
    if 'wind' in groups:
        wind = data[f'wind_lead{lead}_mean']
        columns.update(wind_mean=wind, wind_range=data[f'wind_lead{lead}_max'] - wind)
    assert set(groups) <= set(WEATHER_GROUPS), groups
    return pd.DataFrame(columns, index=data.index)
