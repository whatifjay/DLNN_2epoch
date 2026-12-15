import numpy as np
import pandas as pd
import pytest

from dlnn.snirh import apply_quality_flags, impute_dry_hours, load_snirh, observation_calendar, parse_file

HEADER = 'Precipitação horária (mm),FLAG,Temperatura do ar horária (°C),FLAG,'


def write_export(path, name_and_code, rows):
    lines = ['SNIRH - SISTEMA NACIONAL DE INFORMAÇÃO DE RECURSOS HÍDRICOS', '',
             f'DATA,{name_and_code},,{name_and_code},,', ',' + HEADER] + rows
    path.write_bytes('\n'.join(lines).encode('latin-1'))


def test_station_code_is_the_last_bracket(tmp_path):
    # regression: names like "ROSÁRIO (CAPELINS)" used to be read as code "CAPELINS"
    f = tmp_path / 'x.csv'
    write_export(f, 'ROSÁRIO (CAPELINS) (22M/03UG)', ['01/01/2024 00:00,0.2,,11.5,,'])
    df = parse_file(f)
    assert df.station_code.iloc[0] == '22M/03UG'
    assert df.station_name.iloc[0] == 'ROSÁRIO (CAPELINS)'


def test_values_and_blanks(tmp_path):
    f = tmp_path / 'x.csv'
    write_export(f, 'ALANDROAL (21M/02UG)', ['01/01/2024 00:00,0.2,,11.5,,', '01/01/2024 01:00,,,10.9,,'])
    df = parse_file(f)
    assert df.timestamp_utc.tolist() == list(pd.to_datetime(['2024-01-01 00:00', '2024-01-01 01:00']))
    assert df.precip_mm.iloc[0] == 0.2 and pd.isna(df.precip_mm.iloc[1])
    assert df.temp_c.tolist() == [11.5, 10.9]


def test_newer_download_wins(tmp_path):
    for period, value in (('2024-01-01_to_2025-01-01', '0.2'), ('2024-01-01_to_2026-01-01', '0.4')):
        folder = tmp_path / period / '2024'
        folder.mkdir(parents=True)
        write_export(folder / 'A.csv', 'ALANDROAL (21M/02UG)', [f'01/01/2024 00:00,{value},,11.5,,'])
    df = load_snirh(tmp_path)
    assert len(df) == 1 and df.precip_mm.iloc[0] == 0.4


def test_apply_quality_flags(tmp_path):
    flags = tmp_path / 'flags.csv'
    pd.DataFrame([{'station_code': 'A', 'variable': 'precip_mm', 'start': '2024-01-01 01:00', 'end': '2024-01-01 01:00',
                   'reason': 'test', 'severity': 'exclude'},
                  {'station_code': 'A', 'variable': 'temp_c', 'start': '2024-01-01 00:00', 'end': '2024-01-01 02:00',
                   'reason': 'test', 'severity': 'review'}]).to_csv(flags, index=False)
    obs = pd.DataFrame({'station_code': 'A', 'timestamp_utc': pd.date_range('2024-01-01', periods=3, freq='h'),
                        'precip_mm': [1.0, 2.0, 3.0], 'temp_c': [10.0, 11.0, 12.0]})
    out = apply_quality_flags(obs, flags)
    assert out.precip_mm.isna().tolist() == [False, True, False]
    assert out.temp_c.notna().all()          # 'review' flags are not applied by default
    assert obs.precip_mm.notna().all()       # input is not modified


def test_observation_calendar_preserves_values_masks_and_end_of_hour_boundaries(tmp_path):
    flags = tmp_path / 'flags.csv'
    pd.DataFrame([
        {'station_code': 'A', 'variable': 'all', 'start': '2024-01-01 06:00', 'end': '2024-01-01 06:00',
         'severity': 'exclude'},
        {'station_code': 'A', 'variable': 'precip_mm', 'start': '2024-01-01 07:00', 'end': '2024-01-01 07:00',
         'severity': 'exclude'},
        {'station_code': 'A', 'variable': 'temp_c', 'start': '2024-01-01 10:00', 'end': '2024-01-01 10:00',
         'severity': 'exclude'},
        {'station_code': 'A', 'variable': 'all', 'start': '2024-01-01 01:00', 'end': '2024-01-01 01:00',
         'severity': 'review'},
    ]).to_csv(flags, index=False)
    obs = pd.DataFrame({
        'station_code': ['A'] * 8,
        'station_name': ['Alpha'] * 8,
        'timestamp_utc': pd.to_datetime([f'2024-01-01 {hour:02d}:00' for hour in (0, 1, 2, 3, 4, 5, 6, 10)]),
        'precip_mm': [99., 0., np.nan, -1., -np.inf, np.inf, 4., 8.],
        'temp_c': np.arange(10., 18.),
        'precip_flag': ['source flag'] * 8,
        'temp_flag': ['temperature flag'] * 8,
    })
    original = obs.copy(deep=True)
    out = observation_calendar(obs, ['A', 'B'], '2024-01-01', '2024-01-02', flags)
    assert len(out) == 2 * 48 and not out.duplicated(['station_code', 'timestamp_utc']).any()
    assert out.timestamp_utc.min() == pd.Timestamp('2024-01-01 01:00')
    assert out.timestamp_utc.max() == pd.Timestamp('2024-01-03 00:00')
    assert out.groupby(['station_code', 'day']).size().eq(24).all()
    a = out[out.station_code == 'A'].set_index('timestamp_utc')
    assert a.station_name.eq('Alpha').all() and out.source_present.sum() == 7
    assert a.loc['2024-01-01 01:00', 'precip_mm'] == 0  # review does not exclude
    assert a.loc['2024-01-01 01:00', 'precip_flag'] == 'source flag'
    assert a.loc['2024-01-01 01:00', 'temp_flag'] == 'temperature flag'
    assert a.loc['2024-01-01 02:00', 'source_present'] and a.loc['2024-01-01 02:00', 'eligible_missing']
    for hour in (3, 4, 5):
        row = a.loc[f'2024-01-01 {hour:02d}:00']
        assert row.precip_invalid and not row.eligible_missing and pd.isna(row.precip_mm)
    assert a.loc['2024-01-01 03:00', 'raw_precip_mm'] == -1
    assert np.isinf(a.loc['2024-01-01 04:00', 'raw_precip_mm'])
    assert np.isinf(a.loc['2024-01-01 05:00', 'raw_precip_mm'])
    all_flag = a.loc['2024-01-01 06:00']
    assert all_flag.precip_qc_excluded and not all_flag.eligible_missing
    assert all_flag.raw_precip_mm == 4 and all_flag.raw_temp_c == 16
    assert pd.isna(all_flag.precip_mm) and pd.isna(all_flag.temp_c)
    absent_excluded = a.loc['2024-01-01 07:00']
    assert not absent_excluded.source_present and absent_excluded.precip_qc_excluded
    assert not absent_excluded.precip_invalid and not absent_excluded.eligible_missing
    assert a.loc['2024-01-01 08:00', 'eligible_missing'] and pd.isna(a.loc['2024-01-01 08:00', 'precip_mm'])
    temp_only = a.loc['2024-01-01 10:00']
    assert temp_only.precip_mm == 8 and not temp_only.precip_qc_excluded and pd.isna(temp_only.temp_c)
    b = out[out.station_code == 'B']
    assert b.eligible_missing.all() and not b.source_present.any() and b.precip_mm.isna().all()
    pd.testing.assert_frame_equal(obs, original)


@pytest.mark.parametrize('timestamps', [
    ['2024-01-01 01:00', '2024-01-01 01:00'],
    ['2024-01-01 01:00', '2024-01-01 02:30'],
    ['2024-01-01 01:00', None],
])
def test_observation_calendar_rejects_duplicate_or_nonhourly_keys(tmp_path, timestamps):
    obs = pd.DataFrame({'station_code': ['A', 'A'], 'timestamp_utc': pd.to_datetime(timestamps),
                        'precip_mm': [0., 0.], 'temp_c': [10., 10.]})
    with pytest.raises(ValueError):
        observation_calendar(obs, ['A'], '2024-01-01', '2024-01-01', tmp_path / 'unused.csv')


@pytest.mark.parametrize(('context', 'cap', 'missing', 'expected'), [
    (1, 1, [20], 1),
    (12, 1, [20], 1),
    (3, 1, [20, 22], 0),
    (3, 2, [20, 22], 2),
    (3, 2, [20, 23, 26], 0),  # recursive group has three NaNs, not two local pairs
    (3, 4, [20, 23, 26, 29], 4),
    (3, 4, [20, 23, 26, 29, 32], 0),
    (12, 4, [13, 25, 37, 49], 4),
    (1, 2, [20, 21], 2),
    (3, 1, [20, 24], 2),  # separate groups can share observed zero context
    (3, 1, [2], 0),
    (3, 1, [70], 0),
])
def test_dry_imputation_context_recursive_groups_and_nan_caps(context, cap, missing, expected):
    rain = pd.Series(0., index=pd.date_range('2024-01-01 01:00', periods=72, freq='h'), name='precip_mm')
    rain.iloc[missing] = np.nan
    original = rain.copy(deep=True)
    eligible = rain.isna()
    original_eligible = eligible.copy(deep=True)
    filled, flags = impute_dry_hours(rain, eligible, context, cap)
    assert flags.sum() == expected and flags.dtype == bool
    assert flags.index.equals(rain.index) and flags.name == rain.name and filled.name == rain.name
    assert filled[flags].eq(0).all()
    pd.testing.assert_series_equal(filled[~flags], rain[~flags])
    pd.testing.assert_series_equal(rain, original)
    pd.testing.assert_series_equal(eligible, original_eligible)


@pytest.mark.parametrize('bad_value', [0.2, -1., np.inf, -np.inf, np.nan])
def test_dry_imputation_blocks_rain_invalid_values_and_nonimputable_outages(bad_value):
    rain = pd.Series(0., index=pd.date_range('2024-01-01 01:00', periods=48, freq='h'))
    rain.iloc[20] = np.nan
    eligible = rain.isna()
    rain.iloc[18] = bad_value  # outside the eligible mask, including a non-imputable NaN
    filled, flags = impute_dry_hours(rain, eligible, require_dry_day=False)
    assert not flags.any()
    pd.testing.assert_series_equal(filled, rain)


def test_dry_imputation_requires_zero_observed_interior_and_does_not_propagate():
    rain = pd.Series(0., index=pd.date_range('2024-01-01 01:00', periods=48, freq='h'))
    rain.iloc[[20, 23, 26]] = np.nan
    filled, flags = impute_dry_hours(rain, rain.isna(), max_missing=2, require_dry_day=False)
    assert not flags.any() and filled.iloc[[20, 23, 26]].isna().all()
    rain.iloc[21] = 0.1  # inside a recursively expanded group
    _, flags = impute_dry_hours(rain, rain.isna(), max_missing=4, require_dry_day=False)
    assert not flags.any()


def test_dry_day_rule_checks_all_observed_target_day_hours_but_leaves_other_missing_values():
    rain = pd.Series(0., index=pd.date_range('2024-01-01 01:00', periods=48, freq='h'))
    rain.iloc[[5, 20]] = np.nan
    eligible = rain.isna()
    eligible.iloc[5] = False  # an outage outside the local context stays missing
    filled, flags = impute_dry_hours(rain, eligible)
    assert flags.sum() == 1 and flags.iloc[20] and pd.isna(filled.iloc[5])
    rain.iloc[0] = 0.1  # beyond local context, but on the same UTC rain day
    _, strict = impute_dry_hours(rain, eligible, require_dry_day=True)
    _, local = impute_dry_hours(rain, eligible, require_dry_day=False)
    assert not strict.any() and local.sum() == 1


def test_dry_imputation_crosses_midnight_using_end_of_hour_rain_days():
    rain = pd.Series(0., index=pd.date_range('2024-01-01 01:00', periods=72, freq='h'))
    rain.iloc[[23, 24]] = np.nan  # 00:00 belongs to Jan 1; 01:00 belongs to Jan 2
    filled, flags = impute_dry_hours(rain, rain.isna(), max_missing=2)
    assert flags.sum() == 2 and filled.iloc[[23, 24]].eq(0).all()
    rain.iloc[30] = 0.2  # outside context, but on the second touched rain day
    _, flags = impute_dry_hours(rain, rain.isna(), max_missing=2)
    assert not flags.any()
    rain.iloc[24] = 0.
    rain.iloc[30] = 0.
    rain.iloc[25] = 0.2  # next rain day, beyond N=1 context of midnight
    _, flags = impute_dry_hours(rain, rain.isna(), context_hours=1)
    assert flags.sum() == 1 and flags.iloc[23]


def test_dry_imputation_is_order_independent_and_recovers_complete_days():
    rain = pd.Series(0., index=pd.date_range('2024-01-01 01:00', periods=72, freq='h'), name='rain')
    rain.iloc[[5, 30, 31, 60]] = np.nan
    days = (rain.index - pd.Timedelta(hours=1)).normalize()
    assert rain.groupby(days).count().eq(24).sum() == 0
    filled, flags = impute_dry_hours(rain, rain.isna(), max_missing=2)
    assert flags.sum() == 4 and filled.groupby(days).count().eq(24).sum() == 3
    shuffled = rain.sample(frac=1, random_state=42)
    actual, actual_flags = impute_dry_hours(shuffled, rain.isna(), max_missing=2)
    assert actual.index.equals(shuffled.index) and actual_flags.index.equals(shuffled.index)
    pd.testing.assert_series_equal(actual, filled.reindex(shuffled.index))
    pd.testing.assert_series_equal(actual_flags, flags.reindex(shuffled.index))


@pytest.mark.parametrize('kind', ['missing_hour', 'duplicate', 'off_hour'])
def test_dry_imputation_rejects_incomplete_or_duplicate_hour_calendars(kind):
    index = pd.date_range('2024-01-01 01:00', periods=48, freq='h')
    if kind == 'missing_hour':
        index = index.delete(10)
    elif kind == 'duplicate':
        index = index.insert(10, index[10])
    else:
        index = index + pd.Timedelta(minutes=30)
    rain = pd.Series(0., index=index)
    with pytest.raises(ValueError):
        impute_dry_hours(rain, rain.isna())
