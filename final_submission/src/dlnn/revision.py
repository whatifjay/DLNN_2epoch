"""Rebuild the submitted QC, imputation and rainfall alignment from local sources."""
import hashlib
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from dlnn.features import rain_class, rain_day
from dlnn.paths import EVIDENCE, OPEN_METEO_FORECAST, PROCESSED, QUALITY_FLAGS, STATIONS_IN_USE
from dlnn.rain import build_rain_table, grid_cell, model_inputs, run_sequence, static_inputs
from dlnn.snirh import impute_dry_hours, load_snirh, observation_calendar


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    compression = {'method': 'gzip', 'mtime': 0} if path.suffix == '.gz' else None
    frame.to_csv(path, index=False, compression=compression)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def coverage_stage(config, reports, processed):
    first, last = config['calendar']['first_day'], config['calendar']['last_day']
    obs = load_snirh()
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
    daily['legacy_class'] = rain_class(daily.obs_mm.to_numpy()).to_numpy()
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
    flags = pd.read_csv(QUALITY_FLAGS, parse_dates=['start', 'end'])
    extra = pd.DataFrame([
        {'station_code': '21K/01UG', 'variable': 'precip_mm', 'start': '2025-09-01', 'end': '2025-09-30 23:00',
         'reason': 'low-rain continuation; insufficient evidence for exclusion'},
        {'station_code': '16L/01UG', 'variable': 'precip_mm', 'start': '2026-03-01', 'end': '2026-03-31 23:00',
         'reason': 'low-rain continuation; insufficient evidence for exclusion'}]).assign(severity='review')
    flags = pd.concat([flags, extra], ignore_index=True)
    write_csv(flags, reports / 'quality_decisions.csv')
    write_csv(coverage.reset_index(), reports / 'coverage.csv')
    write_csv(daily, processed / 'daily_obs_qc.csv.gz')
    write_csv(hours.drop(columns=['raw_valid', 'post_valid']), processed / 'observation_calendar.csv.gz')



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
    daily['legacy_class'] = rain_class(daily.obs_mm.to_numpy()).to_numpy()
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
    write_csv(selection, reports / 'station_selection.csv')
    return winner.candidate_id, grid



def alignment_stage(config, reports, processed):
    first, last = config['calendar']['first_day'], config['calendar']['last_day']
    times = pd.date_range(pd.Timestamp(first) + pd.Timedelta(hours=1),
                          pd.Timestamp(last) + pd.Timedelta(days=1), freq='h')
    selection = pd.read_csv(reports / 'station_selection.csv')
    selected = selection[selection.selected].copy()
    stations = pd.read_csv(STATIONS_IN_USE, keep_default_na=False)
    stations = stations[stations.code.isin(selected.station_code)].copy()
    obs = pd.read_csv(processed / 'selected_observations.csv.gz', parse_dates=['timestamp_utc', 'day'], low_memory=False)
    forecasts, canonical = [], {}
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
        for column in pcols:
            invalid = ~np.isfinite(forecast[column]) | forecast[column].lt(0)
            forecast.loc[invalid, column] = np.nan
        if cell in canonical:
            np.testing.assert_array_equal(forecast[pcols].to_numpy(), canonical[cell][pcols].to_numpy(),
                                          err_msg=f'Unequal precipitation sources in cell {cell}')
        else:
            canonical[cell] = forecast.copy()
        forecast['station_code'], forecast['grid_cell'] = row.station_code, cell
        forecasts.append(forecast.reset_index())
    fc = pd.concat(forecasts, ignore_index=True)
    allowed = ['station_code', 'timestamp_utc'] + pcols + tcols
    daily = build_rain_table(fc[allowed], obs, stations, (first, last))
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
    eligibility = []
    for lead in config['leads']:
        x = model_inputs(daily, lead)
        static = static_inputs(daily, lead)
        sequence = run_sequence(daily, lead, detail=True)
        assert not any('temp' in c or c.startswith('obs') for c in x.columns)
        finite = np.isfinite(x).all(axis=1) & np.isfinite(static).all(axis=1) & np.isfinite(sequence).all(axis=(1, 2))
        daily[f'eligible_lead{lead}'] = finite & np.isfinite(daily.obs_mm)
        eligibility.append(daily[f'eligible_lead{lead}'].to_numpy())
    daily['common_eligible'] = np.logical_and.reduce(eligibility)
    return daily, daily[daily.common_eligible].copy()


def rebuild_dataset(config, output):
    """Run the original data stages offline and verify the resulting tables against the supplied tables."""
    with TemporaryDirectory(prefix='agrorain-') as tmp:
        work = Path(tmp)
        coverage_stage(config, work, work)
        chosen, grid = imputation_stage(config, work, work)
        expected = json.loads((EVIDENCE / 'imputation_selection.json').read_text(encoding='utf-8'))
        assert chosen == expected['candidate_id'], 'Rebuilt imputation choice differs'
        pd.testing.assert_frame_equal(grid, pd.read_csv(EVIDENCE / 'imputation_grid.csv'),
                                      check_dtype=False, rtol=0, atol=1e-12)
        daily, model = alignment_stage(config, work, work)
    for name, actual in [('rain_daily_audit.csv.gz', daily), ('rain_model.csv.gz', model)]:
        saved = pd.read_csv(PROCESSED / name, parse_dates=['day'], low_memory=False)
        # Compare as CSV readers see the tables, including missing text and categorical values.
        write_csv(actual, output / name)
        rebuilt = pd.read_csv(output / name, parse_dates=['day'], low_memory=False)
        pd.testing.assert_frame_equal(rebuilt, saved, check_dtype=False, rtol=0, atol=1e-10)
    return output
