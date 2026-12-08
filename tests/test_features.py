import numpy as np
import pandas as pd

from dlnn.features import BLOCK_3H_LABELS, DAILY_LABELS, HOURLY_LABELS, block_3h, rain_class, rain_day, rain_dummies


def test_hourly_thresholds():
    values = [0, 0.1, 2.4, 2.5, 7.5, 7.6, 49.9, 50]
    expected = ['dry', 'light', 'light', 'moderate', 'moderate', 'heavy', 'heavy', 'violent']
    assert list(rain_class(values, 'hourly')) == expected


def test_daily_thresholds():
    values = [0, 0.9, 1, 9.9, 10, 19.9, 20]
    expected = ['dry', 'dry', 'light', 'light', 'heavy', 'heavy', 'very_heavy']
    assert list(rain_class(values, 'daily')) == expected


def test_3h_thresholds():
    values = [0, 0.4, 0.5, 2.4, 2.5, 7.4, 7.5, 60]
    expected = ['dry', 'dry', 'light', 'light', 'moderate', 'moderate', 'heavy', 'heavy']
    assert list(rain_class(values, '3h')) == expected
    assert list(rain_dummies([1], '3h', 'b').columns) == [f'b_{c}' for c in BLOCK_3H_LABELS]


def test_missing_stays_missing():
    assert pd.isna(rain_class([np.nan], 'daily')[0])


def test_dummies_have_every_category_once():
    d = rain_dummies([0, 3, 60], 'hourly', prefix='obs')
    assert list(d.columns) == [f'obs_{c}' for c in HOURLY_LABELS]
    assert d.sum(axis=1).tolist() == [1, 1, 1]
    assert list(rain_dummies([5], 'daily', 'x').columns) == [f'x_{c}' for c in DAILY_LABELS]


def test_end_of_hour_stamps_map_to_ecmwf_blocks_and_days():
    ts = pd.Series(pd.to_datetime(['2024-01-01 00:00', '2024-01-01 01:00', '2024-01-01 03:00', '2024-01-01 04:00']))
    assert block_3h(ts).dt.strftime('%m-%d %H').tolist() == ['12-31 21', '01-01 00', '01-01 00', '01-01 03']
    assert rain_day(ts).dt.strftime('%m-%d').tolist() == ['12-31', '01-01', '01-01', '01-01']
