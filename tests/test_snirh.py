import pandas as pd

from dlnn.snirh import apply_quality_flags, load_snirh, parse_file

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
