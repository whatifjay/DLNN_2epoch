"""Approved AgroRain revision: explicit data stages, isolated from historical outputs."""
import ast
import csv
import hashlib
import inspect
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dlnn.features import rain_class, rain_day
from dlnn.paths import QUALITY_FLAGS, ROOT, SNIRH_ALENTEJO, SNIRH_HOURLY, STATIONS_IN_USE, revision_paths
from dlnn.snirh import load_snirh, observation_calendar, parse_file


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    compression = {'method': 'gzip', 'mtime': 0} if path.suffix == '.gz' else None
    frame.to_csv(path, index=False, compression=compression)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def raw_variable_audit(config, reports):
    """Header presence and actual non-rain hourly values, never model features."""
    first, last = pd.Timestamp(config['calendar']['first_day']), pd.Timestamp(config['calendar']['last_day'])
    inventory, parts = [], []
    for path in sorted(SNIRH_ALENTEJO.glob('*/*/*.csv')):
        lines = path.read_bytes().decode('latin-1').splitlines()
        head = next(i for i, line in enumerate(lines) if line.startswith('DATA,'))
        code = re.match(r'(.*) \(([^()]+)\)$', lines[head].split(',')[1].strip()).group(2)
        header = next(csv.reader([lines[head + 1]]))
        variables = [v for v in header if v and v != 'FLAG']
        for variable in variables:
            inventory.append({'station_code': code, 'variable': variable, 'source': path.relative_to(ROOT).as_posix(),
                              'hourly_or_instantaneous': any(s in variable for s in ('horári', 'instantânea'))})
        hourly = [v for v in variables if any(s in v for s in ('horári', 'instantânea'))]
        rows = [r for r in csv.reader(lines[head + 2:]) if r and re.match(r'\d\d/\d\d/\d{4} \d\d:\d\d$', r[0])]
        timestamps = pd.to_datetime([r[0] for r in rows], format='%d/%m/%Y %H:%M')
        frame = pd.DataFrame({'timestamp_utc': timestamps})
        frame['day'] = rain_day(frame.timestamp_utc)
        frame = frame[frame.day.between(first, last)]
        for variable in hourly:
            i = header.index(variable)
            values = pd.to_numeric(pd.Series([r[i].strip() if len(r) > i else '' for r in rows]), errors='coerce')
            frame[variable] = values.loc[frame.index].to_numpy()
        # Per-variable nonempty source observations; newer export wins for an available value.
        long = frame.melt(id_vars=['timestamp_utc', 'day'], var_name='variable', value_name='value').dropna(subset=['value'])
        long['station_code'], long['_period'] = code, path.parent.parent.name
        parts.append(long)
    write_csv(pd.DataFrame(inventory), reports / 'raw_header_inventory.csv')
    values = pd.concat(parts, ignore_index=True)
    keys = ['station_code', 'timestamp_utc', 'variable']
    values = values.sort_values('_period', kind='stable').drop_duplicates(keys, keep='last')
    coverage = values.groupby(['station_code', 'variable']).agg(valid_hours=('value', lambda x: int(np.isfinite(x).sum())))
    available = pd.DataFrame(inventory)[['station_code', 'variable', 'hourly_or_instantaneous']].drop_duplicates()
    available = available[available.hourly_or_instantaneous].drop(columns='hourly_or_instantaneous')
    coverage = available.merge(coverage.reset_index(), on=['station_code', 'variable'], how='left')
    coverage['valid_hours'] = coverage.valid_hours.fillna(0).astype(int)
    coverage['expected_hours'] = (last - first).days * 24 + 24
    coverage['coverage'] = coverage.valid_hours / coverage.expected_hours
    coverage['potential_issue_below_90pct'] = coverage.coverage < config['coverage_threshold']
    coverage['eligibility_rule'] = False
    coverage['basis'] = 'raw hourly nonmissing finite values; no imputation; header presence separately recorded'
    write_csv(coverage, reports / 'other_variable_coverage.csv')


def coverage_stage(config, reports, processed):
    first, last = config['calendar']['first_day'], config['calendar']['last_day']
    obs = pd.read_csv(SNIRH_HOURLY, parse_dates=['timestamp_utc'])
    # Actual raw parser rerun for provenance, without overwriting the historical interim input.
    reparsed = load_snirh()
    key = ['station_code', 'timestamp_utc']
    compare = ['station_name', 'precip_mm', 'temp_c', 'precip_flag', 'temp_flag']
    pd.testing.assert_frame_equal(obs.set_index(key)[compare].sort_index(), reparsed.set_index(key)[compare].sort_index(),
                                  check_dtype=False, check_names=True)
    stations = pd.read_csv(STATIONS_IN_USE, keep_default_na=False)
    codes = sorted(set(obs.station_code) | set(stations.code))
    hours = observation_calendar(obs, codes, first, last)
    hours['day'] = rain_day(hours.timestamp_utc)
    hours['raw_valid'] = np.isfinite(hours.raw_precip_mm) & (hours.raw_precip_mm >= 0)
    hours['post_valid'] = np.isfinite(hours.precip_mm)
    daily = hours.groupby(['station_code', 'day'], sort=True).agg(
        hours=('timestamp_utc', 'size'), raw_hours=('raw_valid', 'sum'), observed_hours=('post_valid', 'sum'),
        raw_obs_mm=('raw_precip_mm', 'sum'), obs_mm=('precip_mm', 'sum'),
        invalid_hours=('precip_invalid', 'sum'), qc_excluded_hours=('precip_qc_excluded', 'sum'))
    assert daily.hours.eq(24).all()
    daily.loc[daily.raw_hours != 24, 'raw_obs_mm'] = np.nan
    daily.loc[daily.observed_hours != 24, 'obs_mm'] = np.nan
    daily['legacy_class'] = rain_class(daily.obs_mm.to_numpy(), 'daily').to_numpy()
    daily['extreme'] = daily.obs_mm >= config['extreme_cutoff_mm']
    daily = daily.reset_index()
    coverage = daily.groupby('station_code').agg(expected_days=('day', 'size'),
        raw_complete_days=('raw_obs_mm', 'count'), post_qc_complete_days=('obs_mm', 'count'),
        invalid_hours=('invalid_hours', 'sum'), qc_excluded_hours=('qc_excluded_hours', 'sum'))
    hourly = hours.groupby('station_code').agg(raw_valid_hours=('raw_valid', 'sum'),
        post_qc_valid_hours=('post_valid', 'sum'), absent_rows=('source_present', lambda x: int((~x).sum())),
        ordinary_missing_hours=('eligible_missing', 'sum'), temperature_valid_hours=('temp_c', 'count'))
    coverage = coverage.join(hourly)
    coverage['expected_hours'] = coverage.expected_days * 24
    for numerator, name, denominator in [('raw_complete_days', 'raw_daily_coverage', 'expected_days'),
          ('post_qc_complete_days', 'post_qc_daily_coverage', 'expected_days'),
          ('raw_valid_hours', 'raw_hourly_coverage', 'expected_hours'),
          ('post_qc_valid_hours', 'post_qc_hourly_coverage', 'expected_hours'),
          ('temperature_valid_hours', 'temperature_coverage', 'expected_hours')]:
        coverage[name] = coverage[numerator] / coverage[denominator]
    coverage['forecast_catalogue'] = coverage.index.isin(stations.code)
    coverage['potential_rain_issue'] = coverage.post_qc_daily_coverage < config['coverage_threshold']
    coverage['potential_temperature_issue'] = coverage.temperature_coverage < config['coverage_threshold']
    coverage['station_name'] = coverage.index.map(obs.drop_duplicates('station_code').set_index('station_code').station_name)
    annual = daily.assign(year=daily.day.dt.year).groupby(['station_code', 'year']).agg(
        expected_days=('day', 'size'), raw_complete_days=('raw_obs_mm', 'count'), post_qc_complete_days=('obs_mm', 'count'))
    annual['raw_daily_coverage'] = annual.raw_complete_days / annual.expected_days
    annual['post_qc_daily_coverage'] = annual.post_qc_complete_days / annual.expected_days
    flags = pd.read_csv(QUALITY_FLAGS, parse_dates=['start', 'end'])
    counts = []
    for rule in flags.itertuples():
        affected = hours.station_code.eq(rule.station_code) & hours.timestamp_utc.between(rule.start, rule.end)
        variable = 'raw_precip_mm' if rule.variable in ('precip_mm', 'all') else 'raw_temp_c'
        counts.append(int((affected & hours[variable].notna()).sum()) if rule.severity == 'exclude' else 0)
    flags['removed_observed_hours_in_period'] = counts
    flags['counts_overlap'] = True
    flags['review_decision'] = np.where(flags.severity.eq('exclude'),
                                        'retain exclusion; non-imputable', 'retain readings; flagged')
    flags['evidence'] = 'QUALITY_REVIEW_PREFLIGHT.md; historical notebook 02 and nearby observed stations/events'
    flags['certainty'] = np.where(flags.variable.eq('temp_c'), 'isolated physical/temporal spike',
                                 np.where(flags.severity.eq('exclude'),
                                          'inferred fault, no maintenance confirmation', 'unresolved'))
    extra = pd.DataFrame([
        {'station_code': '21K/01UG', 'variable': 'precip_mm', 'start': '2025-09-01', 'end': '2025-09-30 23:00',
         'reason': 'low-rain continuation; insufficient evidence for exclusion'},
        {'station_code': '16L/01UG', 'variable': 'precip_mm', 'start': '2026-03-01', 'end': '2026-03-31 23:00',
         'reason': 'low-rain continuation; insufficient evidence for exclusion'}]).assign(
             severity='review', removed_observed_hours_in_period=0, counts_overlap=False,
             review_decision='retain readings; flagged', evidence='QUALITY_REVIEW_PREFLIGHT.md', certainty='unresolved')
    flags = pd.concat([flags, extra], ignore_index=True)
    write_csv(flags, reports / 'quality_decisions.csv')
    write_csv(coverage.reset_index(), reports / 'coverage.csv')
    write_csv(annual.reset_index(), reports / 'coverage_annual.csv')
    write_csv(daily[daily.extreme], reports / 'extreme_days.csv')
    write_csv(daily, processed / 'daily_obs_qc.csv.gz')
    write_csv(hours.drop(columns=['raw_valid', 'post_valid']), processed / 'observation_calendar.csv.gz')
    raw_variable_audit(config, reports)
    audit = {'first_day': first, 'last_day': last, 'days': int(daily.day.nunique()), 'stations': len(codes),
        'catalogue_stations': int(len(stations)), 'expected_station_hours': len(hours), 'duplicate_hours': 0,
        'raw_parser_matches_interim': True,
        'deduplication': 'existing load_snirh: newer period wins; raw parser rerun matches interim',
        'unique_excluded_observed_precip_hours': int((hours.precip_qc_excluded & hours.raw_precip_mm.notna()).sum()),
        'invalid_precip_hours': int(hours.precip_invalid.sum()), 'extreme_cutoff_mm': config['extreme_cutoff_mm'],
        'extreme_station_days_all_snirh': int(daily.extreme.sum()),
        'extreme_dates_all_snirh': int(daily.loc[daily.extreme, 'day'].nunique()),
        'source_precip_flag_counts': {str(k): int(v) for k, v in obs.precip_flag.value_counts(dropna=False).items()}}
    (reports / 'calendar_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit), flush=True)


def run_stage(stage, config):
    reports, processed = revision_paths(config['run_id'])
    reports.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    if stage != 'S01':
        raise RuntimeError(f'{stage} has not yet been implemented and verified')
    config_part = {k: config[k] for k in ('calendar', 'coverage_threshold', 'extreme_cutoff_mm')}
    source = ''.join(ast.dump(ast.parse(inspect.getsource(f)), include_attributes=False)
                     for f in (coverage_stage, raw_variable_audit, observation_calendar, load_snirh, parse_file, write_csv))
    source += sha256(ROOT / 'src/dlnn/features.py')  # include UTC/category helpers and their constants
    payload = json.dumps(config_part, sort_keys=True) + source + sha256(reports / 'input_hashes.json')
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    marker = reports / f'{stage}_verified.json'
    if marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved['fingerprint'] == fingerprint and all((ROOT / p).is_file() and sha256(ROOT / p) == h
                                                       for p, h in saved['artifacts'].items()):
            print(f'{stage}: reused verified compatible artifacts', flush=True)
            return
        raise RuntimeError(f'{stage} artifacts or inputs changed; inspect checkpoint before rerunning')
    start = datetime.now(timezone.utc)
    coverage_stage(config, reports, processed)
    paths = [reports / f for f in ('coverage.csv', 'coverage_annual.csv', 'raw_header_inventory.csv',
        'other_variable_coverage.csv', 'quality_decisions.csv', 'extreme_days.csv', 'calendar_audit.json')]
    paths += [processed / 'daily_obs_qc.csv.gz', processed / 'observation_calendar.csv.gz']
    result = {'slice': stage, 'fingerprint': fingerprint, 'config': config_part,
        'started_utc': start.isoformat(), 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'artifacts': {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}}
    marker.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    with (reports / 'execution_log.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'slice': stage, 'event': 'data stage executed; agent acceptance checks required',
                                 'finished_utc': result['finished_utc'], 'fingerprint': fingerprint}) + '\n')
