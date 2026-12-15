"""S06 selection boundaries, exact experiment inventory, cache recovery and actual small neural fits."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from test_rain import _tiny_inputs

from dlnn import training as t
from dlnn.paths import ROOT
from dlnn.rain import build_rain_table
from dlnn.revision import sha256


def tiny_run(tmp_path):
    fc, obs, stations = _tiny_inputs(n_days=12)
    data = build_rain_table(False, fc, obs, stations, revised_calendar=('2025-01-01', '2025-01-12'))
    data['sample_id'] = data.station_code + '|' + data.day.dt.strftime('%Y-%m-%d')
    for name in ('imputed_day', 'quality_review'):
        data[name] = False
    data['extreme'] = data.obs_mm >= 50
    data['rain_stratum'] = np.where(data.obs_mm < 1, 'dry', 'wet')
    reports, processed = tmp_path / 'reports', tmp_path / 'processed'
    reports.mkdir()
    processed.mkdir()
    data.to_csv(processed / 'rain_model.csv.gz', index=False)
    dates = pd.date_range('2025-01-01', periods=12)
    rows = []
    for identifier in ('A_b03_g00', 'B_expanding', 'C_month'):
        for fold in range(5):
            val = dates[fold * 2:fold * 2 + 2]
            train = dates[:10].difference(val)
            for day in dates:
                role = 'test' if day in dates[10:] else 'validation' if day in val else 'train'
                inner = 'inner_stop' if day in train[-2:] else 'inner_fit' if day in train else 'not_fitting'
                rows.append(dict(config_id=identifier, fold=fold, day=day, outer_role=role, inner_role=inner))
    pd.DataFrame(rows).to_csv(reports / 'split_dates.csv.gz', index=False)
    (reports / 'environment.json').write_text('{"purpose":"isolated unit tests"}', encoding='utf-8')
    (reports / 'A_selection.json').write_text('{"selected_A":"A_b03_g00","holdout_scores_accessed":false}')
    config = json.loads((ROOT / 'configs/agro_rain_final.json').read_text(encoding='utf-8'))
    config.pop('s06', None)  # legacy/full tests must not inherit the user's selected execution profile
    historical = {'MLP': dict(loss='huber', units=32, layers=2, dropout=.2),
                  'SimpleRNN': dict(loss='huber', units=16, dense=32, dropout=0.)}
    (reports / 'run_manifest.json').write_text(json.dumps({'historical_screen_configs': historical}))
    return config, reports, processed


def test_original_inventory_seeds_and_stage_isolation(tmp_path):
    config, reports, processed = tiny_run(tmp_path)
    grids = t.original_grids()
    assert len(grids['MLP']) == 36 and len(grids['SimpleRNN']) == 12
    jobs = t.tuning_jobs(config, reports, processed)
    assert len(jobs) == 2160
    assert len({json.dumps({k: j[k] for k in ('protocol', 'family', 'architecture', 'lead', 'fold')}, sort_keys=True)
                for j in jobs}) == 2160
    chosen = {p: {f: grid[0] for f, grid in grids.items()} for p in ('A', 'B', 'C')}
    selection = {'architectures': chosen, 'extreme_policy': {p: {'exclude_extremes': False} for p in chosen}}
    oof = t.selected_jobs(config, reports, processed, selection, 'oof')
    assert len(oof) == 990
    for job in oof:
        assert job['seed'] == 100 * job['lead'] + 1000 * job['repeat'] + job['fold']
        data, masks = t.fold_data(job)
        assert not data.day.ge('2025-01-11').any()
        assert not (masks['train'] & masks['score']).any()
    assert sum(j['family'] == 'SimpleRNN_detail' for j in oof) == 105
    with pytest.raises(RuntimeError, match='Frozen decisions'):
        t.freeze_json(reports / 'A_selection.json', {'changed': True})


@pytest.mark.parametrize('family', ['MLP', 'SimpleRNN_detail'])
def test_actual_selected_fit_cache_weights_and_failure(tmp_path, monkeypatch, family):
    config, reports, processed = tiny_run(tmp_path)
    architecture = dict(layers=1, units=4, dropout=0., loss='huber') if family == 'MLP' \
        else dict(units=4, dense=0, dropout=0., loss='huber')
    train = dict(config['training'], max_epochs=1, patience=1)
    job = dict(config_id='A_b03_g00', protocol='A', family=family, method='MLP_huber' if family == 'MLP' else 'RNN_detail',
        lead=7, fold=0, seed=700, repeat=0, architecture=architecture, training=train, exclude_extremes=False,
        cutoff=50., identity=t.common_identity(reports, processed), reports=str(reports), processed=str(processed), phase='oof')
    data, masks = t.fold_data(job)
    actual_build = t.build_point
    received = []
    def observe(values, *args):
        received.append(values)
        return actual_build(values, *args)
    monkeypatch.setattr(t, 'build_point', observe)
    output, fit, key, reused = t.cached_point(job, data, masks)
    assert not reused and fit['best_epoch'] == 1 and np.isfinite(output['prediction']).all()
    assert output['calibration_prediction'].shape == (masks['inner_stop'].sum(),)
    values = t.arrays_for(data, family, 7)
    for actual, mask in zip(received, [masks['inner_fit'], masks['train']]):
        expected = t.take_rows(values, mask)
        if isinstance(expected, list):
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(actual, expected)
    again, _, same_key, reused = t.cached_point(job, data, masks)
    assert reused and key == same_key and len(received) == 2
    np.testing.assert_array_equal(output['prediction'], again['prediction'])
    if family == 'MLP':
        with t.runner_lock(reports):
            results = list(t.job_results([job, dict(job, seed=702)], workers=2))
        assert {record['seed']: record['reused'] for _, record, _ in results} == {700: True, 702: False}
        # A synthetic holdout checks the final gate and saved normalizer/weights; never scientific test rows.
        t.atomic_json(reports / 'point_selection.json', {'holdout_scores_accessed': False, 'purpose': 'unit test'})
        final = dict(job, phase='final', epochs=1, save_weights=True,
                     freeze_sha256=sha256(reports / 'point_selection.json'))
        data, masks = t.fold_data(final, final=True)
        out, _, cache_id, _ = t.cached_point(final, data, masks)
        model = actual_build(t.take_rows(t.arrays_for(data, family, 7), masks['train']), family, architecture, train)
        model.load_weights(reports / 'fit_cache' / f'{cache_id}.weights.h5')
        pred = t.nets.predict(model, t.take_rows(t.arrays_for(data, family, 7), masks['score']))
        np.testing.assert_array_equal(pred, out['residual'])
        bad = dict(final, freeze_sha256='wrong')
        with pytest.raises(RuntimeError, match='unchanged pre-test freeze'):
            t.cached_point(bad, data, masks)
        another_freeze = reports / 'point_selection_full.json'
        t.atomic_json(another_freeze, {'holdout_scores_accessed': False, 'purpose': 'compatible later budget'})
        compatible = dict(final, selection_path=str(another_freeze), freeze_sha256=sha256(another_freeze))
        _, _, reused_key, reused = t.cached_point(compatible, data, masks)
        assert reused and reused_key == cache_id  # no refitting an identical member when a later budget expands
    path = reports / 'fit_cache' / f'{key}.npz'
    path.write_bytes(path.read_bytes() + b'corrupt')
    data, masks = t.fold_data(job)
    with pytest.raises(RuntimeError, match='Invalid S06 cache'):
        t.cached_point(job, data, masks)
    def fail(*args):
        raise RuntimeError('deliberate unit-test build failure')
    monkeypatch.setattr(t, 'build_point', fail)
    with pytest.raises(RuntimeError, match='deliberate'):
        t.cached_point(dict(job, seed=701), data, masks)
    assert 'deliberate unit-test build failure' in (reports / 'fit_failures.jsonl').read_text()


def test_extreme_masks_selection_and_deterministic_aggregation(tmp_path):
    config, reports, processed = tiny_run(tmp_path)
    job = dict(config_id='A_b03_g00', fold=0, reports=str(reports), processed=str(processed))
    data, original = t.fold_data(job)
    data.loc[original['inner_fit'], 'obs_mm'] = 51.
    # One retained fitting date keeps this deliberately extreme tiny case feasible.
    data.loc[data.day.eq(data.loc[original['inner_fit'], 'day'].min()), 'obs_mm'] = 0.
    data.to_csv(processed / 'rain_model.csv.gz', index=False)
    t.screen_inputs.cache_clear()
    _, removed = t.fold_data(dict(job, exclude_extremes=True, cutoff=50.))
    np.testing.assert_array_equal(original['score'], removed['score'])
    np.testing.assert_array_equal(original['inner_stop'], removed['inner_stop'])
    assert removed['train'].sum() < original['train'].sum()
    rows = []
    for excluded in (False, True):
        for lead in (1, 3, 7):
            row = dict(protocol='A', partition='validation', exclude_extremes=excluded, lead=lead, extreme_rows=1)
            row.update({f'{s}_relative_{m}': .8 if excluded else 1. for s, m in
                        [('ordinary', 'MAE'), ('overall', 'MAE'), ('wet', 'MAE'), ('wet', 'RMSE')]})
            rows.append(row)
    sensitivity = pd.DataFrame(rows)
    assert t.choose_extreme_policy(sensitivity)['A']['exclude_extremes']
    sensitivity.loc[sensitivity.exclude_extremes, 'wet_relative_RMSE'] = 1.01
    assert not t.choose_extreme_policy(sensitivity)['A']['exclude_extremes']
    sensitivity.loc[0, 'partition'] = 'test'
    with pytest.raises(ValueError, match='Only validation'):
        t.choose_extreme_policy(sensitivity)
    frame = pd.DataFrame(dict(observed=[0., 2., 55.], predicted=[.1, 1., 50.], raw=[.2, 1., 40.]))
    records = [dict(t.validation_summary(frame, 50.), protocol='A', family='MLP', lead=1, fold=i) for i in range(5)]
    pd.testing.assert_frame_equal(t.aggregate_validation(records, ['protocol']),
                                  t.aggregate_validation(records[::-1], ['protocol']))


def test_runner_rejects_parent_and_orphan_worker_locks(tmp_path):
    code = ('from pathlib import Path; from dlnn.training import runner_lock; '
            f'runner_lock(Path({str(tmp_path)!r}))')
    for worker in (False, True):
        with t.runner_lock(tmp_path, worker=worker):
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
            assert result.returncode != 0 and 'still owns this run' in result.stderr
        with t.runner_lock(tmp_path):
            pass  # stale lock file must not prevent restart after all owners exit


@pytest.mark.parametrize('profile,comparisons', [('full', True), ('proof_of_concept', True), ('proof_of_concept', False)])
def test_pipeline_integration_on_isolated_synthetic_run(tmp_path, monkeypatch, profile, comparisons):
    """Exercise production selection/output branches with a fake fit engine; never claim scientific results."""
    config, reports, processed = tiny_run(tmp_path)
    config['leads'], config['screening_leads'] = [1], [1]
    config['training']['point_repeats'] = 2
    if profile == 'proof_of_concept':
        config['s06'] = dict(profile=profile, tuning='screened', point_repeats=1, final_members=1,
                             comparison_models=comparisons)
    output_reports, output_processed = t.s06_outputs(config, reports, processed)
    input_hash = sha256(processed / 'rain_model.csv.gz')
    (reports / 'S05_ACCEPTANCE.json').write_text('{"status":"accepted","purpose":"unit test"}')
    grids = {family: grid[:1] for family, grid in t.original_grids().items()}
    monkeypatch.setattr(t, 'original_grids', lambda: grids)
    def fake_results(jobs, workers):
        for job in reversed(jobs):  # completion order must not alter decisions
            final = job['phase'] == 'final'
            if final:
                assert (output_reports / 'point_selection.json').is_file()
            else:
                assert job['phase'] != 'tuning' or not (output_reports / 'point_selection.json').exists()
            data, masks = t.fold_data(job, final)
            if not final:
                assert not data.day.ge('2025-01-11').any()
            prediction = data.loc[masks['score'], f'rain_lead{job["lead"]}'].to_numpy()
            part = t.prediction_frame(data, masks['score'], job, prediction)
            key = t.hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
            record = {k: job.get(k) for k in ('phase', 'protocol', 'config_id', 'family', 'method', 'lead', 'fold',
                                             'seed', 'repeat', 'grid_id', 'exclude_extremes')}
            record.update(cache_id=key, architecture=json.dumps(job['architecture'], sort_keys=True),
                          best_epoch=1, wall_seconds=.01, reused=False)
            cal = None
            if not final:
                record.update(t.validation_summary(part, 50.))
            if job['phase'] == 'tuning':
                part = None
            elif final:
                part['residual'] = 0.
            elif job['phase'] == 'oof' and job['method'].startswith('MLP_') and job['repeat'] == 0:
                cal = t.prediction_frame(data, masks['inner_stop'], job,
                                         data.loc[masks['inner_stop'], f'rain_lead{job["lead"]}'].to_numpy())
                cal['partition'] = 'internal_stopping'
            (reports / 'fit_cache').mkdir(exist_ok=True)
            np.savez_compressed(reports / 'fit_cache' / f'{key}.npz', prediction=prediction)
            (reports / 'fit_cache' / f'{key}.json').write_text('{"purpose":"synthetic unit-test fit engine"}')
            yield part, record, cal
    monkeypatch.setattr(t, 'job_results', fake_results)
    t.train_stage(config, reports, processed)
    selection = json.loads((output_reports / 'point_selection.json').read_text())
    assert not selection['holdout_scores_accessed']
    oof = pd.read_csv(output_processed / 'point_oof.csv.gz')
    test = pd.read_csv(output_processed / 'point_test.csv.gz')
    assert oof.partition.eq('validation').all() and test.partition.eq('test').all()
    assert np.isfinite(oof.predicted).all() and np.isfinite(test.predicted).all()
    assert set(test.method) >= {'MLP', 'RNN', 'lookup_median'}
    if comparisons:
        assert set(test.method) >= {'RNN_detail', 'A4', 'A5', 'MLP_mse', 'MLP_huber'}
    assert not oof.duplicated(['protocol', 'method', 'lead', 'repeat', 'sample_id']).any()
    assert (output_reports / 'point_comparisons.csv').is_file() and (output_reports / 'class_scores.csv').is_file()
    execution = json.loads((output_reports / 'point_execution.json').read_text())
    assert execution['holdout_scored_only_after_freeze']
    assert execution['full_scientific_budget_completed'] == (profile == 'full')
    assert sha256(processed / 'rain_model.csv.gz') == input_hash
    if profile == 'proof_of_concept':
        assert not (reports / 'point_selection.json').exists()
        assert not (reports / 'S06_verified.json').exists()
        assert test.member_seeds.dropna().map(lambda s: len(json.loads(s))).eq(1).all()


def test_s06_controls_cannot_mislabel_reduced_work_as_full(tmp_path):
    config, reports, processed = tiny_run(tmp_path)
    assert t.s06_controls(config)['profile'] == 'full'
    for reduced in [dict(tuning='screened'), dict(point_repeats=1), dict(final_members=1), dict(comparison_models=False)]:
        with pytest.raises(ValueError, match='Reduced S06 budgets'):
            t.s06_controls(dict(config, s06=reduced))
    profile = dict(profile='proof_of_concept', tuning='screened', point_repeats=1, final_members=1, comparison_models=True)
    config['s06'] = profile
    assert len(t.tuning_jobs(config, reports, processed)) == 90
    assert t.s06_marker(config) == 'S06_proof_of_concept.json'
    assert t.s06_outputs(config, reports, processed) == (reports / 'proof_of_concept', processed / 'proof_of_concept')
    budget = t.fit_budget(config, reports, processed)
    assert budget['outstanding_neural_jobs'] == 801 and budget['outstanding_model_fit_calls'] == 1476
    config['s06']['comparison_models'] = False
    assert t.fit_budget(config, reports, processed)['outstanding_neural_jobs'] == 297
