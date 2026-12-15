"""S07 boundary, cache and controller checks; production scientific workloads are never launched here."""

import json

import numpy as np
import pandas as pd
import pytest
from test_training import tiny_run

from dlnn import evaluation as e
from dlnn import training as t
from dlnn.revision import sha256


def test_original_probability_definitions_and_invalid_quantiles():
    q = np.tile(np.arange(19, dtype=float), (3, 1))
    p1, p5 = e.nets.exceedance_probability(q, 1.0), e.nets.exceedance_probability(q, 5.0)
    assert ((p1 >= p5) & (p5 >= 0) & (p1 <= 1)).all()
    y = np.array([0.0, 1.0, 5.0])
    point = np.repeat(np.array([1.0, 2.0, 3.0])[:, None], 19, axis=1)
    np.testing.assert_allclose(e.crps(y, point), [1.0, 1.0, 2.0])
    np.testing.assert_allclose(e.crps_ensemble(y, point), e.crps(y, point))
    for bad in [q[:, :18], np.full_like(q, np.nan), -q, q[:, ::-1]]:
        with pytest.raises(ValueError):
            e.validate_quantiles(bad)
    fitted = e.lookup_quantiles([0.0, 0.0], [1.0, 2.0], [0.0, 10.0], [99.0], [99.0])
    np.testing.assert_allclose(fitted[0], np.quantile([0.0, 10.0], e.nets.QUANTILES))


def window_fixture():
    rows = []
    for day, fold in [("2025-01-01", 0), ("2025-01-02", 0), ("2025-01-03", 0), ("2025-01-04", 1), ("2025-01-06", 1)]:
        for lead in (1, 2, 3):
            rows.append(
                dict(
                    protocol="B",
                    partition="validation",
                    fold=fold,
                    station_code="01",
                    day=pd.Timestamp(day),
                    lead=lead,
                    observed=2.0 if day.endswith("02") else 0.0,
                    predicted=float(lead),
                )
            )
    return pd.DataFrame(rows)


def test_window_calendar_fold_partition_and_lead_boundaries():
    frame = window_fixture()
    windows, support = e.window_rows(frame)
    assert len(windows) == 1 and windows.day.iloc[0] == pd.Timestamp("2025-01-01")
    assert windows.lead.tolist() == [1] and windows.lead_d1.tolist() == [2] and windows.lead_d2.tolist() == [3]
    assert support["candidate_starts"] == 5 and support["unavailable_windows"] == 4
    # One wet day invalidates the each-day rule even when the sum is below 5.
    observed = windows[["observed", "observed_d1", "observed_d2"]].to_numpy()
    assert not (observed < 1).all() and (observed.sum(axis=1) < 5).all()
    frame.loc[frame.day.eq("2025-01-03"), "partition"] = "test"
    assert len(e.window_rows(frame)[0]) == 0
    with pytest.raises(ValueError, match="Duplicate"):
        e.window_rows(pd.concat([frame, frame.iloc[[0]]]))


def test_actual_calendar_bootstrap_and_deterministic_ranking():
    days = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-01", "2025-02-02"])
    result = e.paired_interval(days, [1.0, 1.0, -1.0, -1.0])
    assert result["blocks_days"] == 4 and result["blocks_weeks"] == 2
    assert np.isfinite(result["low_weeks"])
    assert np.isnan(e.paired_interval(days[:1], [1.0])["low_weeks"])
    np.testing.assert_array_equal(e.plan_n_driest([0.0, 0.0, 0.0, 1.0], 2), e.plan_n_driest([0.0, 0.0, 0.0, 1.0], 2))
    with pytest.raises(ValueError):
        e.plan_n_driest([np.nan], 1)


def prepared_run(tmp_path, monkeypatch):
    config, reports, processed = tiny_run(tmp_path)
    config["leads"], config["screening_leads"] = [1, 2, 3, 7], [1, 3, 7]
    config["compute"]["workers"] = 1
    config["s06"] = dict(profile="proof_of_concept", tuning="screened", point_repeats=1, final_members=1, comparison_models=True)
    out, data_out = t.s06_outputs(config, reports, processed)
    out.mkdir()
    data_out.mkdir()
    monkeypatch.setattr(e, "paths_for", lambda _: (reports, processed, out, data_out))
    chosen = {
        "MLP": dict(loss="huber", units=32, layers=2, dropout=0.2),
        "SimpleRNN": dict(loss="huber", units=16, dense=32, dropout=0.0),
    }
    selection = dict(architectures={p: chosen for p in "ABC"}, extreme_policy={p: dict(exclude_extremes=False) for p in "ABC"})
    t.atomic_json(out / "point_selection.json", selection)
    frames, calibration = [], []
    for protocol, identifier in t.selected_protocols(reports).items():
        for lead in config["leads"]:
            for fold in range(6):
                final = fold == 5
                job = e.job_base(config, reports, processed, protocol, identifier, lead, -1 if final else fold)
                job.update(family="MLP", method="MLP_huber", seed=100 * lead + fold, phase="final" if final else "oof")
                data, masks = t.fold_data(job, final)
                raw = data[f"rain_lead{lead}"].to_numpy()
                for method in e.POINT + ["MLP + keep zero"]:
                    part = t.prediction_frame(data, masks["score"], dict(job, method=method), raw[masks["score"]])
                    frames.append(part)
                if not final:
                    part = t.prediction_frame(data, masks["inner_stop"], job, raw[masks["inner_stop"]])
                    part["partition"] = "internal_stopping"
                    calibration.append(part)
    frame = pd.concat(frames, ignore_index=True)
    for partition, name in [("validation", "point_oof"), ("test", "point_test")]:
        frame[frame.partition.eq(partition)].to_csv(data_out / f"{name}.csv.gz", index=False)
    pd.concat(calibration).to_csv(data_out / "point_calibration.csv.gz", index=False)
    return config, reports, processed, out, data_out, selection


def fake_job(job):
    data, masks = t.fold_data(job, job["phase"] == "final")
    p = data.loc[masks["score"], ["sample_id", "station_code", "day", "obs_mm", "imputed_day", "extreme"]].copy()
    p = p.rename(columns={"obs_mm": "observed"})
    for name in ("protocol", "config_id", "lead", "fold", "repeat", "seed", "method"):
        p[name] = job[name]
    p["partition"] = "test" if job["phase"] == "final" else "validation"
    if job["kind"] == "quantile":
        p[e.QCOLS] = np.tile(np.arange(19) / 10, (len(p), 1))
    else:
        p["predicted"] = 0.0
        p["raw"] = data.loc[masks["score"], f"rain_lead{job['lead']}"].to_numpy()
    return p, dict(best_epoch=1, cache_id="unit_test_only", reused=True)


def test_probabilistic_and_agriculture_controller_on_temporary_data(tmp_path, monkeypatch):
    config, reports, processed, out, data_out, _ = prepared_run(tmp_path, monkeypatch)
    monkeypatch.setattr(e, "run_job", fake_job)
    report_names, data_names = e.probabilistic_stage(config, reports, processed, out, data_out)
    assert all((out / n).exists() for n in report_names)
    assert all((data_out / n).exists() for n in data_names)
    p = e.read_frame(data_out / "probabilistic_predictions.csv.gz")
    assert set(p.protocol) == set("ABC") and set(p.partition) == {"validation", "test"}
    assert np.isfinite(p.CRPS_row).all() and p.prob_ge1.between(0, 1).all()
    support = pd.read_csv(out / "probabilistic_support.csv")
    assert support.dressing_source.str.contains("epoch selection optimism").any()
    report_names, data_names = e.agriculture_stage(config, reports, processed, out, data_out)
    assert all((out / n).exists() for n in report_names)
    assert all((data_out / n).exists() for n in data_names)
    natural = pd.read_csv(out / "agriculture_daily.csv")
    assert set(natural.threshold) == {1.0, 5.0} and set(natural.method) == set(e.POINT + [e.LOGISTIC, e.QPROB])
    assert not (reports / "S06_verified.json").exists()


def test_dressing_rejects_scored_or_future_calibration(tmp_path, monkeypatch):
    config, reports, processed, out, data_out, _ = prepared_run(tmp_path, monkeypatch)
    monkeypatch.setattr(e, "run_job", fake_job)
    path = data_out / "point_calibration.csv.gz"
    cal = e.read_frame(path)
    oof = e.read_frame(data_out / "point_oof.csv.gz")
    row = oof[oof.protocol.eq("A") & oof.lead.eq(1) & oof.fold.eq(0) & oof.method.eq("MLP")].iloc[0].copy()
    row["method"] = "MLP_huber"
    pd.concat([cal, pd.DataFrame([row])]).to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="Dressing calibration escaped"):
        e.probabilistic_stage(config, reports, processed, out, data_out)


def test_quantile_and_robustness_budgets_and_freeze(tmp_path, monkeypatch):
    config, reports, processed, out, _, selection = prepared_run(tmp_path, monkeypatch)
    assert len(e.quantile_jobs(config, reports, processed, selection)) == 3 * 4 * 5
    assert len(e.robustness_jobs(config, reports, processed, selection)) == 3 * 7 * 3 * 5
    config.pop("s06")
    assert len(e.quantile_jobs(config, reports, processed, selection)) == 3 * 4 * 5 * 3
    jobs = e.robustness_jobs(config, reports, processed, selection)
    assert len(jobs) == 3 * 7 * 3 * 5 * 3
    assert {j["section"] for j in jobs} == {
        "Huber delta1",
        "Huber delta2",
        "Huber delta5",
        "Huber delta10",
        "squared error",
        "pinball median",
        "ReduceLROnPlateau",
    }
    freeze_path = out / "freeze.json"
    e.freeze(freeze_path, {"value": 1})
    e.freeze(freeze_path, {"value": 1})
    with pytest.raises(RuntimeError, match="Incompatible"):
        e.freeze(freeze_path, {"value": 2})


def test_actual_tiny_quantile_and_schedule_cache(tmp_path, monkeypatch):
    config, reports, processed, out, _, selection = prepared_run(tmp_path, monkeypatch)
    for kind in ("quantile", "schedule"):
        job = e.quantile_jobs(config, reports, processed, selection)[-1]
        job.update(
            kind=kind,
            method=kind,
            training=dict(config["training"], max_epochs=1, patience=1),
            architecture=dict(units=4, layers=1, dropout=0.0),
        )
        if kind == "schedule":
            job["architecture"]["loss"] = "huber"
        data, masks, prediction, fit = e.custom_fit(job)
        assert not fit["reused"] and fit["best_epoch"] == 1 and len(prediction) == masks["score"].sum()
        again = e.custom_fit(job)
        assert again[3]["reused"]
        np.testing.assert_array_equal(prediction, again[2])
        if kind == "quantile":
            t.atomic_json(out / "quantile_selection.json", {"test_only": True})
            final = dict(job, phase="final", epochs=1, freeze_sha256=sha256(out / "quantile_selection.json"))
            final_result = e.custom_fit(final)
            assert final_result[2].shape == (final_result[1]["score"].sum(), 19)
            assert e.custom_fit(final)[3]["reused"]
            t.atomic_json(out / "quantile_selection.json", {"test_only": "changed"})
            with pytest.raises(RuntimeError, match="pre-test freeze"):
                e.custom_fit(final)
        path = reports / "s07_fit_cache" / f"{fit['cache_id']}.npz"
        path.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="Corrupt"):
            e.custom_fit(job)
    assert not (out / "S07_proof_of_concept.json").exists()


def test_s07_checkpoint_profile_acceptance_guard(tmp_path, monkeypatch):
    config, reports, processed, out, _, _ = prepared_run(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="independent S06 acceptance"):
        e.run_verified(config)
    (out / t.s06_marker(config)).write_text("{}")
    t.atomic_json(
        out / "S06_ACCEPTANCE.json", dict(status="accepted", computational_checkpoint_sha256=sha256(out / t.s06_marker(config)))
    )
    with pytest.raises(RuntimeError, match="profile"):
        e.run_verified(config)


def test_robustness_controller_on_temporary_data(tmp_path, monkeypatch):
    config, reports, processed, out, data_out, _ = prepared_run(tmp_path, monkeypatch)
    monkeypatch.setattr(e, "run_job", fake_job)
    monkeypatch.setattr(e, "quality_flag_diagnostic", lambda *args: pd.DataFrame([{"purpose": "unit test only"}]))
    # Saved histories/costs have a separate actual-artifact compatibility test below.
    pd.DataFrame(columns=["phase"]).to_csv(out / "point_fit_log.csv", index=False)
    names, data_names = e.robustness_stage(config, reports, processed, out, data_out)
    assert all((out / n).exists() for n in names)
    assert all((data_out / n).exists() for n in data_names)
    sweep = pd.read_csv(out / "robustness_loss_sweep.csv")
    assert len(sweep) == 3 * 7 * 3 and set(sweep.protocol) == set("ABC")
    scope = pd.read_csv(out / "robustness_scope.csv")
    assert len(scope) == 10 and scope.loc[scope.section.eq("selection bias"), "state"].item() == "not applicable"
    schedule = pd.read_csv(out / "robustness_schedule.csv")
    assert schedule.difference.eq(0).all()


def test_actual_provisional_s06_support_for_s07():
    """Cheap key/mask checks on committed actual artifacts; no new model fitting/inference/evaluation stage."""
    config = json.loads((e.ROOT / "configs/agro_rain_final.json").read_text())
    reports, processed, out, data_out = e.paths_for(config)
    marker = out / "S06_proof_of_concept.json"
    before = sha256(marker)
    acceptance = json.loads((out / "S06_ACCEPTANCE.json").read_text())
    assert acceptance["status"] == "accepted_provisional" and acceptance["computational_checkpoint_sha256"] == before
    points = []
    for name in ("oof", "test"):
        frame = pd.read_csv(
            data_out / f"point_{name}.csv.gz",
            parse_dates=["day"],
            usecols=["method", "repeat", "lead", "sample_id", "station_code", "day", "fold", "partition", "protocol"],
            dtype={"station_code": str},
        )
        points.append(frame[frame.method.eq("MLP") & frame.repeat.eq(0)])
    frame = pd.concat(points, ignore_index=True)
    for (protocol, partition), group in frame.groupby(["protocol", "partition"]):
        windows, support = e.window_rows(group)
        assert support["candidate_starts"] > 0
        assert support["evaluated_windows"] + support["unavailable_windows"] == support["candidate_starts"]
        assert (windows.day_d1 if "day_d1" in windows else windows.day).notna().all()
        assert not windows.duplicated(["station_code", "day", "fold"]).any()
    cal = e.read_frame(data_out / "point_calibration.csv.gz")
    full, splits = e.screen_inputs(str(processed), str(reports))
    for (identifier, fold), part in cal.groupby(["config_id", "fold"]):
        allowed = splits[splits.config_id.eq(identifier) & splits.fold.eq(fold) & splits.inner_role.eq("inner_stop")]
        assert set(part.day).issubset(set(allowed.day))
        assert set(part.sample_id).issubset(set(full.sample_id))
    assert sha256(marker) == before


def test_substep_restart_integrity_and_profile_marker(tmp_path, monkeypatch):
    config, reports, processed, out, data_out, _ = prepared_run(tmp_path, monkeypatch)
    original_root = e.ROOT
    for name in ("evaluation", "training", "experiments", "nets", "rain", "validation", "bootstrap", "features"):
        target = tmp_path / "src/dlnn" / f"{name}.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((original_root / "src/dlnn" / f"{name}.py").read_bytes())
    monkeypatch.setattr(e, "ROOT", tmp_path)
    source_marker = out / t.s06_marker(config)
    source_marker.write_text("{}")
    t.atomic_json(
        out / "S06_ACCEPTANCE.json", dict(status="accepted_provisional", computational_checkpoint_sha256=sha256(source_marker))
    )
    calls = []

    def stage(name):
        def execute(*args):
            calls.append(name)
            (out / f"{name}.csv").write_text("actual controller test output\n")
            return [f"{name}.csv"], []

        return execute

    monkeypatch.setattr(e, "probabilistic_stage", stage("11"))
    failing = stage("08")

    def interrupted(*args):
        failing(*args)
        raise RuntimeError("test interruption")

    monkeypatch.setattr(e, "agriculture_stage", interrupted)
    monkeypatch.setattr(e, "robustness_stage", stage("10"))
    with pytest.raises(RuntimeError, match="test interruption"):
        e.run_verified(config)
    assert calls == ["11", "08"] and not (out / "S07_proof_of_concept.json").exists()
    monkeypatch.setattr(e, "agriculture_stage", stage("08"))
    e.run_verified(config)
    assert calls == ["11", "08", "08", "10"]
    e.run_verified(config)
    assert calls == ["11", "08", "08", "10"]
    assert not (reports / "S07_verified.json").exists()
    (out / "11.csv").write_text("tampered")
    with pytest.raises(RuntimeError, match="Changed S07 artifact"):
        e.run_verified(config)
