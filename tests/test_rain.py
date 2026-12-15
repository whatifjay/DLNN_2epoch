import numpy as np

from dlnn.rain import category_scores, classes_from_exceedance, fit_logistic, matching_cutoff, predict_logistic


def test_perfect_and_always_dry_scores():
    obs = ['dry', 'light', 'heavy', 'very_heavy', 'dry']
    perfect = category_scores(obs, obs)
    assert perfect['accuracy'] == 1 and perfect['macro-F1'] == 1 and perfect['ETS >= heavy'] == 1
    dry = category_scores(obs, ['dry'] * 5)
    assert dry['POD >= light'] == 0 and dry['bias >= light'] == 0


def test_higher_class_needs_lower_ones():
    # second row passes the 'very_heavy' cut-off but not 'heavy', so it can only be 'light'
    s = [np.array([0.9, 0.9, 0.1]), np.array([0.9, 0.1, 0.1]), np.array([0.9, 0.9, 0.1])]
    assert list(classes_from_exceedance(s, [0.5, 0.5, 0.5])) == ['very_heavy', 'light', 'dry']


def test_matching_cutoff_reproduces_the_rate():
    x = np.arange(100.0)
    assert (x >= matching_cutoff(x, 0.2)).mean() == 0.2


def test_logistic_recovers_a_clear_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 1))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(0.5 + 2 * X[:, 0])))).astype(float)
    beta = fit_logistic(X, y, l2=0.0)
    assert abs(beta[0] - 0.5) < 0.2 and abs(beta[1] - 2) < 0.3
    assert predict_logistic(beta, np.array([[3.0]]))[0] > 0.95


def test_amount_scores_sign_is_observed_minus_forecast():
    from dlnn.rain import amount_scores
    s = amount_scores([0, 10], [2, 6])
    assert s['mean error (obs - fc)'] == 1.0 and s['MAE'] == 3.0 and s['days'] == 2


def test_forecast_features_ignore_newer_runs():
    # a lead-3 model must not see runs issued 0-2 days ahead
    import pandas as pd

    from dlnn.rain import forecast_features
    row = {f'rain_lead{k}': 1.0 for k in range(8)}
    row.update({f'rain_lead{k}_b{j}': 0.125 for k in range(8) for j in range(8)})
    row.update({f'rain_lead{k}_region': 1.0 for k in range(8)})
    row.update({f'temp_lead{k}_{s}': 15.0 for k in range(8) for s in ('mean', 'max')})
    row.update(doy_sin=0.0, doy_cos=1.0, latitude=38.5, longitude=-7.9, altitude_m=200.0)
    a = pd.DataFrame([row])
    b = a.copy()
    for k in range(3):
        b[f'rain_lead{k}'] = 50.0
        b[f'rain_lead{k}_region'] = 50.0
        b[f'temp_lead{k}_mean'] = 30.0
        for j in range(8):
            b[f'rain_lead{k}_b{j}'] = 6.0
    pd.testing.assert_frame_equal(forecast_features(a, 3), forecast_features(b, 3))


def test_run_history_is_oldest_first_and_starts_at_lead_k():
    import pandas as pd

    from dlnn.rain import run_history
    d = pd.DataFrame([{f'rain_lead{k}': float(k) for k in range(8)}])
    h = run_history(d, 3)
    assert list(h.columns) == [f'log_rain_lead{k}' for k in (7, 6, 5, 4, 3)]


def test_run_sequence_oldest_first_and_no_newer_runs():
    import numpy as np
    import pandas as pd

    from dlnn.rain import run_sequence
    row = {f'rain_lead{k}': float(k) for k in range(8)}
    row.update({f'rain_lead{k}_b{j}': 0.0 for k in range(8) for j in range(8)})
    row.update({f'rain_lead{k}_region': 0.0 for k in range(8)})
    row.update({f'temp_lead{k}_{s}': 10.0 for k in range(8) for s in ('mean', 'max')})
    d = pd.DataFrame([row])
    s = run_sequence(d, 2)
    assert s.shape == (1, 6, 2)
    assert np.allclose(np.expm1(s[0, :, 0]), [7, 6, 5, 4, 3, 2])        # leads 7 -> 2, nothing newer than lead 2
    assert run_sequence(d, 2, detail=True).shape == (1, 6, 7)


def test_decision_scores_counts_both_error_types():
    from dlnn.rain import decision_scores
    s = decision_scores(accept=[1, 1, 0, 0], observed=[0.0, 3.0, 0.2, 8.0], threshold=1.0)
    assert s['rain-affected accepted'] == 1 and s['usable excluded'] == 1
    assert s['% of accepted that were rain-affected'] == 50 and s['% of usable days excluded'] == 50


def test_gap_days_sit_between_train_and_test():
    import pandas as pd

    from dlnn.rain import GAP_DAYS, TEST_START, load_rain_table
    d = load_rain_table()
    assert d.loc[d.split == 'train', 'day'].max() < TEST_START - pd.Timedelta(days=GAP_DAYS - 1)
    assert d.loc[d.split == 'test', 'day'].min() >= TEST_START
    assert set(d.loc[d.split == 'gap', 'day'].dt.strftime('%Y-%m-%d')) <= {f'2025-09-{x}' for x in range(23, 31)}


def test_model_inputs_extend_static_inputs_with_the_run_history():
    import pandas as pd

    from dlnn.rain import model_inputs, run_history, static_inputs
    row = {f'rain_lead{k}': float(k) for k in range(8)}
    row.update({f'rain_lead{k}_b{j}': 0.0 for k in range(8) for j in range(8)})
    row.update({f'rain_lead{k}_region': 0.0 for k in range(8)})
    row.update({f'temp_lead{k}_{s}': 10.0 for k in range(8) for s in ('mean', 'max')})
    row.update(doy_sin=0.0, doy_cos=1.0, latitude=38.5, longitude=-7.9, altitude_m=200.0)
    d = pd.DataFrame([row])
    s, m = static_inputs(d, 2), model_inputs(d, 2)
    assert s.forecast.iloc[0] == 2.0
    assert list(m.columns) == list(s.columns) + list(run_history(d, 2).columns)


def test_temperature_features_ignore_newer_runs():
    # a lead-3 model's temperature inputs must not change when runs issued 0-2 days ahead change
    import pandas as pd

    from dlnn.rain import temperature_features
    values = (('mean', 15.0), ('max', 20.0), ('min', 10.0), ('prev_mean', 14.0))
    row = {f'temp_lead{k}_{s}': v for k in range(8) for s, v in values}
    row['temp_lead4_mean'] = 17.0
    a = pd.DataFrame([row])
    b = a.copy()
    for k in range(3):
        for s in ('mean', 'max', 'min', 'prev_mean'):
            b[f'temp_lead{k}_{s}'] = 30.0
    pd.testing.assert_frame_equal(temperature_features(a, 3), temperature_features(b, 3))
    got = temperature_features(a, 3).iloc[0]
    assert got.temp_dtr == 10.0 and got.temp_change == 1.0 and got.temp_revision == -2.0
    assert list(temperature_features(a, 7).columns) == ['temp_dtr', 'temp_change']     # no newer-than-7 run to compare with


def _tiny_inputs(start='2025-01-01', n_days=4):
    """Two stations, `n_days` rain days from `start`. Forecast lead-k daily total = (day + 1) * (k + 1) at station A
    and twice that at B; lead-k temperature = 10 + day + k; observed daily total = 24 * (day + 1) at A, 0 at B."""
    import pandas as pd
    first = pd.Timestamp(start)
    hours = pd.date_range(first + pd.Timedelta('1h'), first + pd.Timedelta(days=n_days), freq='h')   # end-of-hour stamps
    day = ((hours - pd.Timedelta('1h')).normalize() - first).days.to_numpy()
    fc, obs = [], []
    for code, scale in (('A', 1), ('B', 2)):
        f = pd.DataFrame({'station_code': code, 'timestamp_utc': hours})
        for k in range(8):
            f['precipitation' if k == 0 else f'precipitation_previous_day{k}'] = scale * (day + 1) * (k + 1) / 24
            f['temperature_2m' if k == 0 else f'temperature_2m_previous_day{k}'] = 10.0 + day + k
        fc.append(f)
        obs.append(pd.DataFrame({'station_code': code, 'station_name': code, 'timestamp_utc': hours,
                                 'precip_mm': (day + 1.0) if code == 'A' else 0.0}))
    stations = pd.DataFrame({'code': ['A', 'B'], 'latitude': [38.5, 38.0], 'longitude': [-7.9, -8.0],
                             'altitude': [200, 100], 'telemetria': ['SIM', 'NÃO']})
    return pd.concat(fc, ignore_index=True), pd.concat(obs, ignore_index=True), stations


def test_rain_table_regional_mean_uses_forecasts_only():
    import numpy as np

    from dlnn.rain import build_rain_table
    fc, obs, st = _tiny_inputs()
    t = build_rain_table(apply_flags=False, fc=fc, obs=obs, stations=st).set_index(['station_code', 'day'])
    for k in (1, 7):
        day_mean = t[f'rain_lead{k}'].groupby('day').mean()
        np.testing.assert_allclose(t[f'rain_lead{k}_region'], day_mean.reindex(t.index.get_level_values('day')).to_numpy())
    obs2 = obs.assign(precip_mm=obs.precip_mm * 10)       # observations must not move the regional mean
    t2 = build_rain_table(apply_flags=False, fc=fc, obs=obs2, stations=st).set_index(['station_code', 'day'])
    np.testing.assert_allclose(t2['rain_lead3_region'], t['rain_lead3_region'])


def test_rain_table_previous_day_temperature_and_observation_lags():
    import numpy as np
    import pandas as pd

    from dlnn.rain import build_rain_table
    fc, obs, st = _tiny_inputs()
    a = build_rain_table(apply_flags=False, fc=fc, obs=obs, stations=st).query("station_code == 'A'").set_index('day')
    days = pd.date_range('2025-01-01', periods=4)
    assert list(a.index) == list(days)
    np.testing.assert_allclose(a.obs_mm, [24, 48, 72, 96])
    np.testing.assert_allclose(a.rain_lead2, [3, 6, 9, 12])
    # previous day's lead-k mean temperature comes from day D - 1 (not D + 1); the first day has none
    np.testing.assert_allclose(a.temp_lead3_mean, [13, 14, 15, 16])
    assert np.isnan(a.temp_lead3_prev_mean.iloc[0])
    np.testing.assert_allclose(a.temp_lead3_prev_mean.iloc[1:], [13, 14, 15])
    # observed lags look backwards: obs_mm_d{j} on day D is the total observed on D - j
    assert np.isnan(a.obs_mm_d1.iloc[0])
    np.testing.assert_allclose(a.obs_mm_d1.iloc[1:], [24, 48, 72])
    np.testing.assert_allclose(a.obs_mm_d2.iloc[2:], [24, 48])


def test_rain_table_blanks_gap_filled_forecasts():
    # dlnn.ecmwf fills gaps from leads k-1 and k+1, and k-1 is a NEWER run: filled values must never reach a model
    import numpy as np

    from dlnn.rain import build_rain_table
    fc, obs, st = _tiny_inputs()
    filled = (fc.station_code == 'A') & (fc.timestamp_utc.between('2025-01-02 01:00', '2025-01-02 03:00'))
    fc['precipitation_previous_day3_filled'] = filled
    t = build_rain_table(apply_flags=False, fc=fc, obs=obs, stations=st).set_index(['station_code', 'day'])
    assert np.isnan(t.loc[('A', '2025-01-02'), 'rain_lead3'])           # the day total needs all 24 real hours
    assert np.isnan(t.loc[('A', '2025-01-02'), 'rain_lead3_b0'])        # and the 3-hour block that was filled
    assert t.loc[('A', '2025-01-02'), 'rain_lead3_b1'] == 1.0           # other blocks are untouched: 2 * 4 / 24 * 3
    assert t.loc[('A', '2025-01-01'), 'rain_lead3'] == 4.0 and t.loc[('B', '2025-01-02'), 'rain_lead3'] == 16.0


def test_rain_table_split_leaves_an_8_day_gap_before_the_test_year():
    import pandas as pd

    from dlnn.rain import build_rain_table
    fc, obs, st = _tiny_inputs('2025-09-20', 14)                       # 20 Sep .. 3 Oct 2025
    t = build_rain_table(apply_flags=False, fc=fc, obs=obs, stations=st).query("station_code == 'A'").set_index('day')
    assert set(t.index[t.split == 'train']) == set(pd.date_range('2025-09-20', '2025-09-22'))
    assert set(t.index[t.split == 'gap']) == set(pd.date_range('2025-09-23', '2025-09-30'))
    assert set(t.index[t.split == 'test']) == set(pd.date_range('2025-10-01', '2025-10-03'))


def test_seeps_known_values():
    import numpy as np

    from dlnn.rain import seeps
    p1, t2 = np.full(4, 0.5), np.full(4, 10.0)
    obs = np.array([0.0, 5.0, 0.0, 20.0])
    assert np.allclose(seeps(obs, obs, p1, t2), 0)                          # perfect
    got = seeps(obs, np.array([5.0, 0.0, 20.0, 5.0]), p1, t2)               # light/dry, dry/light, heavy/dry, light/heavy
    assert np.allclose(got, [0.5 * 2, 0.5 * 1 / 0.5, 0.5 * (2 + 3 / 2.5), 0.5 * 3 / 0.5])
    assert np.isnan(seeps([0.0], [0.0], [0.95], [10.0])[0])                 # climate too dry: undefined


def test_seeps_climate_splits_wet_days_two_to_one():
    import numpy as np

    from dlnn.rain import seeps_climate
    obs = np.r_[np.zeros(4), np.arange(1.0, 7.0)]                           # 4 dry, 6 wet days
    c = seeps_climate(['A'] * 10, ['DJF'] * 10, obs).loc[('A', 'DJF')]
    assert c.p1 == 0.4 and c.t2 == np.quantile(np.arange(1.0, 7.0), 2 / 3)


def test_revised_calendar_keeps_missing_targets_and_calendar_lags():
    import pandas as pd

    from dlnn.rain import build_rain_table
    fc, obs, st = _tiny_inputs()
    remove = (obs.station_code == 'A') & obs.timestamp_utc.between('2025-01-02 01:00', '2025-01-03 00:00')
    audit = build_rain_table(False, fc, obs[~remove], st, revised_calendar=('2025-01-01', '2025-01-04'))
    assert len(audit) == 8 and not audit.duplicated(['station_code', 'day']).any()
    a = audit[audit.station_code == 'A'].set_index('day')
    assert np.isnan(a.loc[pd.Timestamp('2025-01-02'), 'obs_mm'])
    assert np.isnan(a.loc[pd.Timestamp('2025-01-03'), 'obs_mm_d1'])
    assert a.loc[pd.Timestamp('2025-01-03'), 'obs_mm_d2'] == 24
    assert a.loc[pd.Timestamp('2025-01-04'), 'obs_mm_d1'] == 72
    assert pd.isna(a.loc[pd.Timestamp('2025-01-02'), 'wet'])


def test_revised_region_counts_unique_cells_and_requires_them_all():
    import pandas as pd
    import pytest

    from dlnn.rain import build_rain_table
    fc, obs, st = _tiny_inputs()
    fc = pd.concat([fc, fc[fc.station_code == 'B'].assign(station_code='C')], ignore_index=True)
    obs = pd.concat([obs, obs[obs.station_code == 'B'].assign(station_code='C', station_name='C')], ignore_index=True)
    st = pd.concat([st, st[st.code == 'B'].assign(code='C')], ignore_index=True)
    revised = build_rain_table(False, fc, obs, st, revised_calendar=('2025-01-01', '2025-01-04'))
    np.testing.assert_allclose(revised.loc[revised.day.eq('2025-01-01'), 'rain_lead1_region'], 3)  # (2 + 4) / 2 cells
    assert revised.rain_lead1_region_available_cells.eq(2).all()
    missing = fc.station_code.isin(['B', 'C']) & fc.timestamp_utc.eq('2025-01-02 01:00')
    fc.loc[missing, 'precipitation_previous_day1'] = np.nan
    revised = build_rain_table(False, fc, obs, st, revised_calendar=('2025-01-01', '2025-01-04'))
    assert revised.loc[revised.day.eq('2025-01-02'), 'rain_lead1_region'].isna().all()
    assert revised.loc[revised.day.eq('2025-01-02'), 'rain_lead1_region_available_cells'].eq(1).all()
    fc.loc[fc.station_code.eq('C'), 'precipitation_previous_day2'] = 999
    with pytest.raises(ValueError, match='Conflicting forecasts'):
        build_rain_table(False, fc, obs, st, revised_calendar=('2025-01-01', '2025-01-04'))


def test_rain_only_features_ignore_temperature_observed_lags_and_newer_leads():
    import pandas as pd

    from dlnn.rain import build_rain_table, model_inputs, run_sequence
    fc, obs, st = _tiny_inputs()
    d = build_rain_table(False, fc, obs, st, revised_calendar=('2025-01-01', '2025-01-04'))
    options = dict(include_temperature=False, strict_missing=True)
    x = model_inputs(d, 3, **options)
    seq = run_sequence(d, 3, detail=True, **options)
    assert seq.shape == (8, 5, 5) and np.isfinite(seq).all()
    assert not any('temp' in c or c.startswith('obs') for c in x.columns)
    changed = d.copy()
    for column in d:
        if column.startswith(('temp_', 'obs_mm_d')) or column.startswith(tuple(f'rain_lead{k}' for k in range(3))):
            changed[column] = np.nan
    pd.testing.assert_frame_equal(x, model_inputs(changed, 3, **options))
    np.testing.assert_array_equal(seq, run_sequence(changed, 3, detail=True, **options))
    changed.loc[0, 'rain_lead7'] = np.nan
    strict = model_inputs(changed, 3, **options)
    assert pd.isna(strict.loc[0, 'runs_mean']) and pd.isna(strict.loc[0, 'runs_spread'])
    changed.loc[1, 'rain_lead3_b0'] = np.nan
    strict = model_inputs(changed, 3, **options)
    assert pd.isna(strict.loc[1, 'wet_blocks']) and pd.isna(strict.loc[1, 'log_max3h'])
    assert np.isnan(run_sequence(changed, 3, detail=True, **options)[1, -1, 3])
