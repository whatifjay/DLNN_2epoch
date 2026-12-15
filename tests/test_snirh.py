import numpy as np
import pandas as pd
import pytest

from dlnn.snirh import apply_quality_flags, load_snirh, observation_calendar, parse_file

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
