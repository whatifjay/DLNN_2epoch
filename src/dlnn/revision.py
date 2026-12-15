"""Approved AgroRain revision: explicit data stages, isolated from historical outputs."""
import ast
import csv
import hashlib
import inspect
import json
import re
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from dlnn.features import rain_class, rain_day
from dlnn.paths import (
    ECMWF_CLEAN_DIR,
    OPEN_METEO_FORECAST,
    QUALITY_FLAGS,
    ROOT,
    SNIRH_ALENTEJO,
    SNIRH_HOURLY,
    STATIONS_IN_USE,
    revision_paths,
)
from dlnn.rain import build_rain_table, model_inputs, run_sequence, static_inputs
from dlnn.snirh import impute_dry_hours, load_snirh, observation_calendar, parse_file
from dlnn.temperature import grid_cell
from dlnn.validation import (
    date_calendar,
    expanding_folds,
    fixed_block_holdout,
    inner_stopping_dates,
    month_folds,
    stratified_block_folds,
)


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


def imputation_stage(config, reports, processed):
    hours = pd.read_csv(processed / 'observation_calendar.csv.gz', parse_dates=['timestamp_utc', 'day'])
    original = hours.precip_mm.copy()
    daily_qc = pd.read_csv(processed / 'daily_obs_qc.csv.gz', parse_dates=['day'])
    baseline = pd.read_csv(reports / 'coverage.csv').set_index('station_code')
    stations = pd.read_csv(STATIONS_IN_USE, keep_default_na=False)
    st = stations[['code', 'name', 'latitude', 'longitude', 'altitude', 'uid']].rename(columns={'code': 'station_code'})
    st['grid_cell'] = grid_cell(st.latitude, st.longitude)
    groups = [(code, group.index.to_numpy(), pd.Series(group.precip_mm.to_numpy(),
               index=pd.DatetimeIndex(group.timestamp_utc), name='precip_mm'), group.eligible_missing.to_numpy(bool))
              for code, group in hours.groupby('station_code', sort=True)]
    grid, details, flags_by_id = [], [], {}
    for context, limit, dry in product(*[config['imputation_grid'][k]
                                      for k in ('context_hours', 'max_missing', 'require_dry_day')]):
        candidate = f'h{context:02}_n{limit}_dry{int(dry)}'
        filled = np.zeros(len(hours), dtype=bool)
        for code, positions, series, eligible in groups:
            _, flag = impute_dry_hours(series, eligible, context_hours=context, max_missing=limit, require_dry_day=dry)
            filled[positions] = flag.to_numpy()
        values = original.to_numpy().copy()
        values[filled] = 0.0
        audit = pd.DataFrame({'station_code': hours.station_code, 'day': hours.day,
                              'valid': np.isfinite(values), 'imputed': filled})
        day = audit.groupby(['station_code', 'day'], sort=True).agg(valid_hours=('valid', 'sum'),
                                                                    imputed_hours=('imputed', 'sum'))
        day['complete'] = day.valid_hours.eq(24)
        cov = day.groupby('station_code').agg(complete_days=('complete', 'sum'), imputed_hours=('imputed_hours', 'sum'))
        cov['complete_day_coverage'] = cov.complete_days / baseline.expected_days
        cov['recovered_complete_days'] = cov.complete_days - baseline.post_qc_complete_days
        cov['qualifies'] = (cov.complete_day_coverage >= config['coverage_threshold']) & cov.index.isin(st.station_code)
        cov['candidate_id'] = candidate
        cov['raw_complete_days'] = baseline.raw_complete_days
        cov['post_qc_complete_days'] = baseline.post_qc_complete_days
        cov['expected_days'] = baseline.expected_days
        cov['raw_daily_coverage'] = baseline.raw_daily_coverage
        cov['post_qc_daily_coverage'] = baseline.post_qc_daily_coverage
        cov['post_imputation_hourly_coverage'] = (baseline.post_qc_valid_hours + cov.imputed_hours) / baseline.expected_hours
        qualifying = cov.index[cov.qualifies]
        usable_day = day[day.index.get_level_values('station_code').isin(qualifying) & day.complete]
        row = {'candidate_id': candidate, 'context_hours': context, 'max_missing': limit, 'require_dry_day': dry,
            'imputed_hours_all_stations': int(filled.sum()),
            'recovered_complete_days_all': int(cov.recovered_complete_days.sum()),
            'qualifying_stations': int(cov.qualifies.sum()),
            'qualifying_grid_cells': int(st.loc[st.station_code.isin(qualifying), 'grid_cell'].nunique()),
            'selected_complete_days': int(cov.loc[qualifying, 'complete_days'].sum()),
            'selected_imputed_hours': int(cov.loc[qualifying, 'imputed_hours'].sum()),
            'selected_imputed_complete_days': int((usable_day.imputed_hours > 0).sum()),
            'imputed_target_hour_fraction': float(usable_day.imputed_hours.sum() / max(len(usable_day) * 24, 1)),
            'imputed_target_day_fraction': float((usable_day.imputed_hours > 0).sum() / max(len(usable_day), 1))}
        grid.append(row)
        details.append(cov.reset_index())
        flags_by_id[candidate] = filled
        print(f'{candidate}: {row["qualifying_stations"]} qualifying stations; '
              f'{row["imputed_hours_all_stations"]} hours imputed', flush=True)
    grid = pd.DataFrame(grid)
    assert len(grid) == 24 and grid.candidate_id.is_unique
    primary = grid[grid.require_dry_day & (grid.context_hours >= 3)].sort_values(
        ['qualifying_stations', 'imputed_hours_all_stations', 'context_hours', 'max_missing'],
        ascending=[False, True, False, True], kind='stable')
    winner = primary.iloc[0]
    flags = flags_by_id[winner.candidate_id]
    hours['post_qc_precip_mm'] = original
    hours['imputed'] = flags
    hours.loc[flags, 'precip_mm'] = 0.0
    np.testing.assert_array_equal(hours.loc[~flags, 'precip_mm'], original.loc[~flags])
    assert not (flags & ~hours.eligible_missing.to_numpy()).any()
    daily = hours.groupby(['station_code', 'day'], sort=True).agg(
        valid_hours=('precip_mm', 'count'), obs_mm=('precip_mm', 'sum'), imputed_hours=('imputed', 'sum'))
    daily.loc[daily.valid_hours != 24, 'obs_mm'] = np.nan
    daily['imputed_day'] = daily.imputed_hours > 0
    daily['observed_only'] = daily.obs_mm.notna() & ~daily.imputed_day
    daily['extreme'] = daily.obs_mm >= config['extreme_cutoff_mm']
    daily['legacy_class'] = rain_class(daily.obs_mm.to_numpy(), 'daily').to_numpy()
    daily = daily.reset_index().merge(daily_qc.rename(columns={'obs_mm': 'post_qc_obs_mm'}).drop(
        columns=['extreme', 'legacy_class']), on=['station_code', 'day'], validate='one_to_one')
    all_coverage = pd.concat(details, ignore_index=True)
    selected_cov = all_coverage.loc[all_coverage.candidate_id.eq(winner.candidate_id)].drop(columns='candidate_id')
    selection = selected_cov.merge(st, on='station_code', how='left', validate='one_to_one')
    selection['selected'] = selection.qualifies
    selection['reason'] = np.select([selection.selected, ~selection.station_code.isin(st.station_code)],
        ['at least90percent complete rain days after approved imputation', 'no existing forecast catalogue mapping'],
        default='below90percent complete rain days')
    selected_codes = selection.loc[selection.selected, 'station_code']
    selected_hours = hours[hours.station_code.isin(selected_codes)]
    write_csv(selected_hours, processed / 'selected_observations.csv.gz')
    write_csv(daily, processed / 'daily_obs_imputed.csv.gz')
    write_csv(hours.loc[flags, ['station_code', 'timestamp_utc', 'day', 'raw_precip_mm', 'post_qc_precip_mm', 'precip_mm']],
              processed / 'imputed_hours.csv.gz')
    write_csv(grid, reports / 'imputation_grid.csv')
    write_csv(pd.concat(details, ignore_index=True), reports / 'imputation_coverage.csv')
    write_csv(selection, reports / 'station_selection.csv')
    daily['period'] = np.select([daily.day >= pd.Timestamp(config['protocol_b']['test_start']),
        daily.day > pd.Timestamp(config['protocol_b']['development_end'])], ['test', 'gap'], default='development')
    periods = daily.groupby(['station_code', 'period']).agg(expected_days=('day', 'size'),
        raw_complete_days=('raw_obs_mm', 'count'), post_qc_complete_days=('post_qc_obs_mm', 'count'),
        final_complete_days=('obs_mm', 'count'), imputed_hours=('imputed_hours', 'sum'), imputed_days=('imputed_day', 'sum'))
    periods['final_coverage'] = periods.final_complete_days / periods.expected_days
    write_csv(periods.reset_index(), reports / 'coverage_periods.csv')
    reference = config['imputation_reference']
    reference_id = f'h{reference["context_hours"]:02}_n{reference["max_missing"]}_dry{int(reference["require_dry_day"])}'
    effective = {'context_hours': int(winner.context_hours), 'max_missing': int(winner.max_missing), 'require_dry_day': True}
    result = {'candidate_id': winner.candidate_id, 'configuration': effective, 'reference_id': reference_id,
        'reference_qualifying_stations': int(grid.loc[grid.candidate_id.eq(reference_id), 'qualifying_stations'].iloc[0]),
        'selected_stations': len(selected_codes),
        'selected_grid_cells': int(selection.loc[selection.selected, 'grid_cell'].nunique()),
        'selected_complete_station_days': int(winner.selected_complete_days),
        'selected_imputed_complete_days': int(winner.selected_imputed_complete_days),
        'selected_imputed_hours': int(winner.selected_imputed_hours), 'cutoff_mm': config['extreme_cutoff_mm'],
        'selection_used_predictive_scores': False,
        'rule': 'Primary full-day-zero context>=3h; maximize additional qualifying stations, then minimize imputed hours, '
                'prefer longer context/lower missing cap.1h/no-full-day remain diagnostics.',
        'limitation': 'Station eligibility uses all-period availability and is retrospective; same population forA/B/C.'}
    (reports / 'imputation_selection.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


def alignment_stage(config, reports, processed):
    first, last = config['calendar']['first_day'], config['calendar']['last_day']
    times = pd.date_range(pd.Timestamp(first) + pd.Timedelta(hours=1),
                          pd.Timestamp(last) + pd.Timedelta(days=1), freq='h')
    selection = pd.read_csv(reports / 'station_selection.csv')
    selected = selection[selection.selected].copy()
    stations = pd.read_csv(STATIONS_IN_USE, keep_default_na=False)
    stations = stations[stations.code.isin(selected.station_code)].copy()
    obs = pd.read_csv(processed / 'selected_observations.csv.gz', parse_dates=['timestamp_utc', 'day'], low_memory=False)
    forecasts, mapping, coverage, canonical = [], [], [], {}
    pcols = ['precipitation' if k == 0 else f'precipitation_previous_day{k}' for k in range(8)]
    tcols = ['temperature_2m' if k == 0 else f'temperature_2m_previous_day{k}' for k in range(8)]
    for row in selected.itertuples():
        uid = str(int(row.uid))
        path = OPEN_METEO_FORECAST / 'ecmwf_ifs025' / f'{uid}.csv'
        meta = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        if any(meta['units'].get(column) != 'mm' for column in pcols):
            raise ValueError(f'Unexpected precipitation units: {uid}')
        if meta['station']['code'] != row.station_code or str(meta['station']['uid']) != uid:
            raise ValueError(f'Forecast metadata identity mismatch: {row.station_code}')
        if sha256(path) != meta['sha256']:
            raise ValueError(f'Forecast CSV differs from its metadata hash: {uid}')
        coordinates = {tuple(request['returned_coordinates']) for request in meta['requests']}
        if len(coordinates) != 1:
            raise ValueError(f'Conflicting returned grid coordinates: {uid}')
        lat, lon = coordinates.pop()
        cell = f'{lat:.2f}_{lon:.2f}'
        if cell != row.grid_cell:
            raise ValueError(f'Catalogue and returned grid cell disagree: {uid}')
        raw = pd.read_csv(path, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
        if raw.index.has_duplicates or not raw.index.equals(raw.index.floor('h')):
            raise ValueError(f'Duplicate/off-hour forecast timestamps: {uid}')
        forecast = raw.reindex(times).copy()
        forecast.index.name = 'timestamp_utc'
        forecast['source_hour_present'] = times.isin(raw.index)
        history = pd.read_csv(ECMWF_CLEAN_DIR / f'{uid}.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc')
        history = history.reindex(times)
        for k, column in enumerate(pcols):
            forecast[f'{column}_raw'] = forecast[column]
            invalid = forecast[column].notna() & (~np.isfinite(forecast[column]) | (forecast[column] < 0))
            forecast[f'invalid_lead{k}'] = invalid
            forecast.loc[invalid, column] = np.nan
            old_flag = history.get(f'{column}_filled', pd.Series(False, index=times)).fillna(False).astype(bool)
            forecast[f'history_filled_lead{k}'] = old_flag.to_numpy()
            forecast[f'{column}_filled'] = old_flag.to_numpy() & forecast[column].isna()
            forecast[f'source_missing_lead{k}'] = forecast[column].isna()
            valid = np.flatnonzero(forecast[column].notna().to_numpy())
            boundary = np.arange(len(times)) < valid[0] if len(valid) else np.ones(len(times), dtype=bool)
            forecast[f'archive_boundary_lead{k}'] = boundary & forecast[column].isna()
        mapping.append({'station_code': row.station_code, 'uid': uid, 'grid_cell': cell, 'grid_latitude': lat,
                        'grid_longitude': lon, 'raw_csv_sha256': meta['sha256'],
                        'raw_csv': path.relative_to(ROOT).as_posix()})
        if cell in canonical:
            np.testing.assert_array_equal(forecast[pcols].to_numpy(), canonical[cell][pcols].to_numpy(),
                                          err_msg=f'Unequal precipitation sources in cell {cell}')
        else:
            canonical[cell] = forecast.copy()
            day = rain_day(pd.Series(times))
            for k, column in enumerate(pcols):
                values = forecast[column].to_numpy()
                complete = pd.DataFrame({'day': day, 'valid': np.isfinite(values)}).groupby('day').valid.sum().eq(24)
                coverage.append({'grid_cell': cell, 'lead': k, 'expected_hours': len(times),
                    'valid_hours': int(np.isfinite(values).sum()), 'complete_days': int(complete.sum()),
                    'expected_days': int(len(complete)), 'invalid_hours': int(forecast[f'invalid_lead{k}'].sum()),
                    'historical_cross_lead_fills': int(forecast[f'history_filled_lead{k}'].sum()),
                    'recovered_real_raw_hours': int((forecast[f'history_filled_lead{k}'] & forecast[column].notna()).sum()),
                    'archive_boundary_hours': int(forecast[f'archive_boundary_lead{k}'].sum()),
                    'interior_missing_hours': int((forecast[column].isna() & ~forecast[f'archive_boundary_lead{k}']).sum())})
        forecast['station_code'], forecast['grid_cell'] = row.station_code, cell
        forecasts.append(forecast.reset_index())
    fc = pd.concat(forecasts, ignore_index=True)
    write_csv(fc, processed / 'forecast_hourly_audit.csv.gz')
    write_csv(pd.DataFrame(mapping), reports / 'grid_mapping.csv')
    write_csv(pd.DataFrame(coverage), reports / 'forecast_coverage.csv')
    # Reuse original aggregation, lags and feature formulas; revised mode changes joins and regional weighting only.
    allowed = ['station_code', 'timestamp_utc'] + pcols + tcols + [f'{p}_filled' for p in pcols]
    daily = build_rain_table(apply_flags=False, fc=fc[allowed], obs=obs, stations=stations,
                             revised_calendar=(first, last))
    if daily.duplicated(['station_code', 'day']).any() or len(daily) != len(selected) * len(times) // 24:
        raise ValueError('Aligned station-day audit calendar is incomplete or duplicated')
    daily['sample_id'] = daily.station_code + '|' + daily.day.dt.strftime('%Y-%m-%d')
    daily['extreme'] = daily.obs_mm >= config['extreme_cutoff_mm']
    daily['rain_stratum'] = pd.cut(daily.obs_mm, [-np.inf, 1, 10, 20, config['extreme_cutoff_mm'], np.inf],
                                   labels=['dry', 'light', 'heavy', 'very_heavy', 'extreme'], right=False)
    review = pd.read_csv(reports / 'quality_decisions.csv')
    daily['quality_review'] = False
    for rule in review[review.severity.eq('review') & review.variable.isin(['precip_mm', 'all'])].itertuples():
        boundaries = rain_day(pd.Series([pd.Timestamp(rule.start), pd.Timestamp(rule.end)])).to_numpy()
        mask = daily.station_code.eq(rule.station_code) & daily.day.between(boundaries[0], boundaries[1])
        daily.loc[mask, 'quality_review'] = True
    features, eligibility = {}, []
    for lead in config['leads']:
        x = model_inputs(daily, lead, include_temperature=False, strict_missing=True)
        static = static_inputs(daily, lead, include_temperature=False, strict_missing=True)
        sequence = run_sequence(daily, lead, detail=True, include_temperature=False, strict_missing=True)
        assert not any('temp' in c or c.startswith('obs') for c in x.columns)
        finite = np.isfinite(x).all(axis=1) & np.isfinite(static).all(axis=1) & np.isfinite(sequence).all(axis=(1, 2))
        daily[f'eligible_lead{lead}'] = finite & np.isfinite(daily.obs_mm)
        eligibility.append(daily[f'eligible_lead{lead}'].to_numpy())
        features[str(lead)] = {'MLP': list(x.columns), 'SimpleRNN_static': list(static.columns),
            'SimpleRNN_sequence_shape': list(sequence.shape[1:]), 'temperature': False, 'observed_lags': False}
    daily['common_eligible'] = np.logical_and.reduce(eligibility)
    eligible = daily[daily.common_eligible].copy()
    write_csv(daily, processed / 'rain_daily_audit.csv.gz')
    write_csv(eligible, processed / 'rain_model.csv.gz')
    exclusions = daily.groupby('station_code').agg(audit_days=('day', 'size'), complete_target_days=('obs_mm', 'count'),
                                                  common_model_days=('common_eligible', 'sum'))
    exclusions['unusable_target_days'] = exclusions.audit_days - exclusions.complete_target_days
    exclusions['forecast_feature_exclusions_among_valid_targets'] = exclusions.complete_target_days - exclusions.common_model_days
    write_csv(exclusions.reset_index(), reports / 'model_eligibility.csv')
    (reports / 'feature_contract.json').write_text(json.dumps(features, indent=2) + '\n', encoding='utf-8')
    result = {'stations': len(selected), 'cells': len(canonical), 'audit_station_days': len(daily),
        'complete_target_days': int(daily.obs_mm.notna().sum()), 'common_model_station_days': len(eligible),
        'common_model_dates': int(eligible.day.nunique()), 'extreme_model_station_days': int(eligible.extreme.sum()),
        'imputed_model_station_days': int(eligible.imputed_day.sum()), 'calendar_first': first, 'calendar_last': last,
        'regional_denominator': 'all selected unique cells required, each counted once',
        'raw_recovery': 'all selected station CSVs and metadata checked locally; no network acquisition',
        'historical_cross_lead_fills_used_for_model': False, 'temperature_inputs': False, 'observed_lag_inputs': False}
    (reports / 'join_coverage.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


def split_stage(config, reports, processed):
    calendar = pd.date_range(config['calendar']['first_day'], config['calendar']['last_day'], freq='D')
    audit = pd.read_csv(processed / 'rain_daily_audit.csv.gz', parse_dates=['day'], low_memory=False)
    data = pd.read_csv(processed / 'rain_model.csv.gz', parse_dates=['day'], low_memory=False)
    availability = audit.assign(available=audit.obs_mm.notna().astype(int)).pivot(
        index='day', columns='station_code', values='available').reindex(calendar).fillna(0)
    a = config['protocol_a']
    test_a = fixed_block_holdout(calendar, availability, a['test_fraction'], a['test_block_days'], config['seed'])
    holdout = pd.DataFrame({'day': calendar, 'is_test': calendar.isin(test_a)})
    write_csv(holdout, reports / 'A_holdout.csv')  # exists before any candidate or training fit
    b = config['protocol_b']
    chronological_dev = calendar[calendar <= pd.Timestamp(b['development_end'])]
    chronological_test = calendar[calendar >= pd.Timestamp(b['test_start'])]
    candidates = []
    for block, gap in product(a['block_days'], a['gap_days']):
        identifier = f'A_b{block:02}_g{gap:02}'
        dev, folds = stratified_block_folds(calendar, test_a, block, gap, a['folds'], availability, config['seed'])
        candidates.append((identifier, 'A', block, gap, dev, test_a, folds))
    folds_b = expanding_folds(chronological_dev, b['initial_months'], b['folds'], b['gap_days'])
    candidates.append(('B_expanding', 'B', 7, b['gap_days'], chronological_dev, chronological_test, folds_b))
    c = config['protocol_c']
    folds_c = [(chronological_dev[train], chronological_dev[val])
               for train, val in month_folds(chronological_dev, c['folds'], c['gap_days'])]
    candidates.append(('C_month', 'C', 7, c['gap_days'], chronological_dev, chronological_test, folds_c))
    dates, counts, samples, representation, statuses = [], [], [], [], []
    criteria = config['feasibility']
    for identifier, protocol, block, gap, dev, test, folds in candidates:
        issues = []
        for fold, (train, val) in enumerate(folds):
            inner_fit, stop = inner_stopping_dates(train, protocol, gap, config['training']['inner_fraction'],
                                                   block, config['seed'] + fold)
            roles = pd.Series('unused', index=calendar, name='outer_role')
            roles.loc[calendar.isin(test)] = 'test'
            roles.loc[calendar.isin(dev)] = 'future_development' if protocol == 'B' else 'fold_embargo'
            if protocol == 'B':
                roles.loc[calendar.isin(dev) & (calendar < folds[0][1].min())] = 'warmup'
                before_score = (calendar < val.min()) & (calendar >= val.min() - pd.Timedelta(days=gap))
                roles.loc[calendar.isin(dev) & before_score] = 'fold_embargo'
            if protocol == 'A':
                roles.loc[~calendar.isin(test) & ~calendar.isin(dev)] = 'outer_embargo'
            else:
                outer_gap = (calendar > pd.Timestamp(b['development_end'])) & (calendar < pd.Timestamp(b['test_start']))
                roles.loc[outer_gap] = 'outer_gap'
            roles.loc[calendar.isin(train)] = 'train'
            roles.loc[calendar.isin(val)] = 'validation'
            inner = pd.Series('not_fitting', index=calendar, name='inner_role')
            inner.loc[calendar.isin(train)] = 'inner_embargo'
            inner.loc[calendar.isin(inner_fit)] = 'inner_fit'
            inner.loc[calendar.isin(stop)] = 'inner_stop'
            frame = pd.DataFrame({'day': calendar, 'config_id': identifier, 'protocol': protocol,
                                  'fold': fold, 'outer_role': roles.to_numpy(), 'inner_role': inner.to_numpy()})
            dates.append(frame)
            sample = data[['sample_id', 'station_code', 'day']].merge(frame, on='day', validate='many_to_one')
            samples.append(sample[['config_id', 'fold', 'sample_id', 'outer_role', 'inner_role']])
            fitting_dates = date_calendar(sample.loc[sample.outer_role.eq('train'), 'day'])
            scoring_dates = date_calendar(sample.loc[sample.outer_role.eq('validation'), 'day'])
            fitting_inner = date_calendar(sample.loc[sample.inner_role.eq('inner_fit'), 'day'])
            stopping_dates = date_calendar(sample.loc[sample.inner_role.eq('inner_stop'), 'day'])
            reasons = []
            for values, minimum, label in [(fitting_dates, criteria['minimum_fitting_dates'], 'fitting'),
                (fitting_inner, criteria['minimum_inner_fitting_dates'], 'inner fitting'),
                (stopping_dates, criteria['minimum_stopping_dates'], 'stopping'),
                (scoring_dates, criteria['minimum_scoring_dates'], 'scoring')]:
                if len(values) < minimum:
                    reasons.append(f'{label} has{len(values)} eligible dates; requires{minimum}')
            # At least one real consecutive three-day station window must survive the scored partition.
            val_sample = sample[sample.outer_role.eq('validation')].sort_values(['station_code', 'day'])
            windows = 0
            for _, group in val_sample.groupby('station_code'):
                d = group.day.to_numpy(dtype='datetime64[D]')
                windows += int(((np.diff(d)[:-1] == np.timedelta64(1, 'D'))
                                & (np.diff(d)[1:] == np.timedelta64(1, 'D'))).sum())
            if not windows:
                reasons.append('no consecutive three-day eligible scoring window')
            if reasons:
                issues.append(f'fold{fold}: ' + '; '.join(reasons))
            count = {'config_id': identifier, 'protocol': protocol, 'fold': fold, 'block_days': block, 'gap_days': gap,
                'train_calendar_dates': len(train), 'validation_calendar_dates': len(val),
                'test_calendar_dates': len(test), 'development_calendar_dates': len(dev),
                'train_eligible_dates': len(fitting_dates), 'validation_eligible_dates': len(scoring_dates),
                'inner_fit_eligible_dates': len(fitting_inner), 'inner_stop_eligible_dates': len(stopping_dates),
                'train_rows': int(sample.outer_role.eq('train').sum()),
                'validation_rows': int(sample.outer_role.eq('validation').sum()),
                'test_rows': int(sample.outer_role.eq('test').sum()),
                'inner_fit_rows': int(sample.inner_role.eq('inner_fit').sum()),
                'inner_stop_rows': int(sample.inner_role.eq('inner_stop').sum()), 'scored_three_day_windows': windows,
                'train_fraction_calendar': len(train) / len(calendar), 'validation_fraction_calendar': len(val) / len(calendar),
                'test_fraction_calendar': len(test) / len(calendar), 'feasible': not reasons, 'reason': '; '.join(reasons)}
            counts.append(count)
            for partition in ('train', 'validation', 'test'):
                subset = sample[sample.outer_role.eq(partition)]
                for dimension, labels, reference in [
                    ('year', subset.day.dt.year, data.day.dt.year),
                    ('month', subset.day.dt.month, data.day.dt.month),
                    ('weekday', subset.day.dt.day_of_week, data.day.dt.day_of_week),
                    ('station', subset.station_code, data.station_code)]:
                    actual = labels.value_counts()
                    for label, reference_count in reference.value_counts().items():
                        amount = int(actual.get(label, 0))
                        reference_share = reference_count / len(data)
                        actual_share = amount / len(subset) if len(subset) else np.nan
                        representation.append({'config_id': identifier, 'fold': fold, 'partition': partition,
                            'dimension': dimension, 'category': str(label), 'rows': amount,
                            'reference_share': reference_share, 'actual_share': actual_share,
                            'deviation_percentage_points': 100 * (actual_share - reference_share)})
        statuses.append({'config_id': identifier, 'protocol': protocol, 'block_days': block, 'gap_days': gap,
                          'status': 'infeasible' if issues else 'feasible', 'reason': ' | '.join(issues)})
    write_csv(pd.concat(dates, ignore_index=True), reports / 'split_dates.csv.gz')
    write_csv(pd.DataFrame(counts), reports / 'split_counts.csv')
    write_csv(pd.concat(samples, ignore_index=True), reports / 'split_samples.csv.gz')
    write_csv(pd.DataFrame(representation), reports / 'split_representation.csv')
    write_csv(pd.DataFrame(statuses), reports / 'candidate_feasibility.csv')
    freeze = {'fixed_A_test_dates': len(test_a), 'A_test_fraction': len(test_a) / len(calendar),
        'A_test_hash': sha256(reports / 'A_holdout.csv'), 'seed': config['seed'],
        'A_allocation_inputs': 'year/month/weekday and valid-SNIRH station availability counts only',
        'A_candidates': 16,
        'B_initial_calendar_window': '12months from2024-02-03, then8day embargo; source gaps remain unavailable',
        'B_C_test': [b['test_start'], config['calendar']['last_day']], 'B_C_development_end': b['development_end'],
        'C_original': config['baseline_commit'],
        'C_revised': 'exact month_folds; revised common data/features and inner stopping',
        'inner_epoch_policy': 'normalize/probe on inner fitting rows; '
                              'refit fresh on all outer fitting rows for the selected epoch',
        'final_policy': 'five fresh full-development members, median inner-selected epoch, '
                        'same procedure for A/B/C; original seeds',
        'feasibility': criteria, 'feasibility_basis': 'frozen pretraining calendar support; not selected from scores',
        'model_training_started': False, 'holdout_model_scores_accessed': False,
        'historical_test_exposure': 'B/C period repeatedly inspected in original project; '
                                   'A/B tests overlap and are not independent'}
    (reports / 'split_freeze.json').write_text(json.dumps(freeze, indent=2) + '\n', encoding='utf-8')
    print(pd.DataFrame(statuses).to_string(index=False), flush=True)


def run_stage(stage, config):
    if stage == 'S07':
        from dlnn.evaluation import run_verified
        return run_verified(config)
    reports, processed = revision_paths(config['run_id'])
    marker_reports, marker_name = reports, f'{stage}_verified.json'
    reports.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    if stage == 'S01':
        execute = coverage_stage
        config_part = {k: config[k] for k in ('calendar', 'coverage_threshold', 'extreme_cutoff_mm')}
        functions = (coverage_stage, raw_variable_audit, observation_calendar, load_snirh, parse_file, write_csv)
        paths = [reports / f for f in ('coverage.csv', 'coverage_annual.csv', 'raw_header_inventory.csv',
            'other_variable_coverage.csv', 'quality_decisions.csv', 'extreme_days.csv', 'calendar_audit.json')]
        paths += [processed / 'daily_obs_qc.csv.gz', processed / 'observation_calendar.csv.gz']
    elif stage == 'S02':
        execute = imputation_stage
        config_part = {k: config[k] for k in ('calendar', 'coverage_threshold', 'extreme_cutoff_mm',
                                             'imputation_grid', 'imputation_reference', 'protocol_b')}
        functions = (imputation_stage, impute_dry_hours, grid_cell, write_csv)
        paths = [reports / f for f in ('imputation_grid.csv', 'imputation_coverage.csv',
                                      'station_selection.csv', 'coverage_periods.csv', 'imputation_selection.json')]
        paths += [processed / f for f in ('selected_observations.csv.gz', 'daily_obs_imputed.csv.gz', 'imputed_hours.csv.gz')]
    elif stage == 'S03':
        execute = alignment_stage
        config_part = {k: config[k] for k in ('calendar', 'leads', 'extreme_cutoff_mm',
                                             'temperature_inputs', 'observed_lag_inputs')}
        functions = (alignment_stage, build_rain_table, model_inputs, static_inputs, run_sequence, grid_cell, write_csv)
        paths = [reports / f for f in ('grid_mapping.csv', 'forecast_coverage.csv', 'model_eligibility.csv',
                                      'feature_contract.json', 'join_coverage.json')]
        paths += [processed / f for f in ('forecast_hourly_audit.csv.gz', 'rain_daily_audit.csv.gz', 'rain_model.csv.gz')]
    elif stage == 'S04':
        execute = split_stage
        config_part = {k: config[k] for k in ('calendar', 'protocol_a', 'protocol_b', 'protocol_c',
                                             'training', 'feasibility', 'seed')}
        functions = (split_stage, write_csv)
        paths = [reports / f for f in ('A_holdout.csv', 'split_dates.csv.gz', 'split_counts.csv', 'split_samples.csv.gz',
                                      'split_representation.csv', 'candidate_feasibility.csv', 'split_freeze.json')]
    elif stage == 'S05':
        from dlnn.experiments import (
            configure_cpu,
            point_arrays,
            point_fold,
            run_screen_job,
            score_breakdown,
            screen_inputs,
            screen_results,
            screen_stage,
            select_a_predictions,
            take_rows,
            train_inner_refit,
        )
        execute = screen_stage
        config_part = {k: config[k] for k in ('screening_leads', 'protocol_a', 'training', 'seed', 'compute')}
        functions = (screen_stage, select_a_predictions, score_breakdown, point_fold, point_arrays,
                     train_inner_refit, take_rows, configure_cpu, run_screen_job, screen_inputs, screen_results, write_csv)
        paths = [reports / f for f in ('screen_fit_log.csv', 'screen_fold_metrics.csv', 'A_screening.csv',
                                      'screen_matched_metrics.csv', 'control_screening.csv', 'A_selection.json')]
        paths += [processed / 'screen_oof.csv.gz']
    elif stage == 'S06':
        from dlnn.training import s06_controls, s06_marker, s06_outputs, train_stage
        execute = train_stage
        out_reports, out_processed = s06_outputs(config, reports, processed)
        out_reports.mkdir(parents=True, exist_ok=True)
        out_processed.mkdir(parents=True, exist_ok=True)
        marker_reports, marker_name = out_reports, s06_marker(config)
        config_part = {k: config[k] for k in ('leads', 'screening_leads', 'training', 'seed', 'compute',
                                             'extreme_cutoff_mm', 'temperature_inputs', 'observed_lag_inputs')}
        config_part['s06'] = s06_controls(config)
        functions = (train_stage, write_csv)
        paths = [out_reports / f for f in ('point_tuning.csv', 'point_architectures.json', 'extreme_sensitivity.csv',
            'point_policy.json', 'point_selection.json', 'point_fit_log.csv', 'point_validation_scores.csv',
            'point_test_scores.csv', 'class_scores.csv', 'class_reliability.csv', 'point_prediction_coverage.csv',
            'point_comparisons.csv', 'point_slices.csv', 'point_execution.json', 'point_freeze_events.jsonl',
            'point_cache_manifest.json')]
        paths += [out_processed / f for f in ('point_oof.csv.gz', 'point_test.csv.gz', 'point_calibration.csv.gz',
                                         'class_predictions.csv.gz', 'extreme_sensitivity_oof.csv.gz')]
    else:
        raise RuntimeError(f'{stage} has not yet been implemented and verified')
    source = ''.join(ast.dump(ast.parse(inspect.getsource(f)), include_attributes=False)
                     for f in functions)
    source += sha256(ROOT / 'src/dlnn/features.py')  # include UTC/category helpers and their constants
    if stage == 'S03':
        source += sha256(ROOT / 'src/dlnn/rain.py')
    if stage == 'S04':
        source += sha256(ROOT / 'src/dlnn/validation.py')
    if stage == 'S05':
        source += sha256(ROOT / 'src/dlnn/nets.py') + sha256(ROOT / 'src/dlnn/rain.py')
    if stage == 'S06':
        source += ''.join(sha256(ROOT / f'src/dlnn/{name}.py')
                          for name in ('training', 'experiments', 'nets', 'rain', 'validation', 'bootstrap'))
        source += sha256(reports / 'S05_ACCEPTANCE.json')
    payload = json.dumps(config_part, sort_keys=True) + source + sha256(reports / 'input_hashes.json')
    if stage != 'S01':
        payload += sha256(reports / f'S{int(stage[1:]) - 1:02}_verified.json')
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    marker = marker_reports / marker_name
    if marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        required = {p.relative_to(ROOT).as_posix() for p in paths}
        compatible = (saved['fingerprint'] == fingerprint and set(saved['artifacts']) == required
                      and all((ROOT / p).is_file() and sha256(ROOT / p) == h for p, h in saved['artifacts'].items()))
        if compatible and stage == 'S06':
            inventory = json.loads((marker_reports / 'point_cache_manifest.json').read_text(encoding='utf-8'))
            compatible = all((reports / p).is_file() and sha256(reports / p) == h for p, h in inventory.items())
        if compatible:
            print(f'{stage}: reused verified compatible artifacts', flush=True)
            return
        raise RuntimeError(f'{stage} artifacts or inputs changed; inspect checkpoint before rerunning')
    start = datetime.now(timezone.utc)
    execute(config, reports, processed)
    result = {'slice': stage, 'fingerprint': fingerprint, 'config': config_part,
        'started_utc': start.isoformat(), 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'artifacts': {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}}
    if stage == 'S06':
        result['profile'] = s06_controls(config)['profile']
        result['full_scientific_budget_completed'] = result['profile'] == 'full'
    marker.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    with (reports / 'execution_log.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'slice': stage, 'event': 'data stage executed; agent acceptance checks required',
                                 'finished_utc': result['finished_utc'], 'fingerprint': fingerprint}) + '\n')
