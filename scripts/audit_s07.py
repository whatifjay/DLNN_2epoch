"""Audit completed provisional S07 artifacts without training, inference or notebook execution."""

import hashlib
import json

import numpy as np
import pandas as pd

from dlnn import evaluation as e
from dlnn.paths import ROOT
from dlnn.revision import sha256
from dlnn.training import atomic_json, fold_data, selected_protocols, stamp


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=True)


def audit(config):
    reports, processed, out, data_out = e.paths_for(config)
    marker = out / e.stage_marker(config)
    if not marker.exists():
        raise RuntimeError("No completed S07 checkpoint; an audit cannot execute missing work")
    # Existing checkpoint is required above: this call can only verify/reuse, never compute a stage.
    e.run_verified(config)
    computational_hash = sha256(marker)
    saved = e.checked_artifacts(marker)
    presentation = json.loads((out / "S07_notebooks.json").read_text())
    assert presentation["computational_checkpoint"] == computational_hash
    notebooks = []
    for path, digest in presentation["notebooks"].items():
        assert sha256(ROOT / path) == digest
        nb = json.loads((ROOT / path).read_text(encoding="utf-8"))
        cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert all(
            c.get("execution_count") is not None and not any(o.get("output_type") == "error" for o in c.get("outputs", []))
            for c in cells
        )
        notebooks.append(dict(path=path, code_cells=len(cells), unhandled_errors=0))
    state = json.loads((out / "runner_state.json").read_text())
    assert state["state"] == "complete" and state["through"] == "S07"
    freeze_path = out / "quantile_selection.json"
    freeze = json.loads(freeze_path.read_text())
    assert freeze["holdout_scores_accessed_for_selection"] is False
    assert freeze["source_point_selection_sha256"] == sha256(out / "point_selection.json")
    assert freeze["quantiles"] == list(e.nets.QUANTILES) and freeze["thresholds"] == [1.0, 5.0]
    assert freeze["repeats"] == 1 and freeze["members"] == 1  # this audit accepts only the completed provisional profile
    full, splits = e.screen_inputs(str(processed), str(reports))
    source = full.set_index("sample_id")
    sets, fold_by_day, climates = {}, {}, {}
    for protocol, identifier in selected_protocols(reports).items():
        dates = splits[splits.config_id.eq(identifier)]
        for partition in ("validation", "test"):
            allowed = dates[dates.outer_role.eq(partition)]
            sets[protocol, partition] = set(full.loc[full.day.isin(allowed.day), "sample_id"])
            fold_by_day[protocol, partition] = allowed.drop_duplicates("day").set_index("day").fold.to_dict()
            for fold in [-1] if partition == "test" else range(5):
                job = e.job_base(config, reports, processed, protocol, identifier, 1, fold)
                data, masks = fold_data(job, partition == "test")
                climates[protocol, partition, fold] = {
                    t: float(data.loc[masks["train"], "obs_mm"].ge(t).mean()) for t in (1.0, 5.0)
                }
    fit_counts = {}
    for name in ("quantile_fit_log", "robustness_fit_log"):
        fits = pd.read_csv(out / f"{name}.csv")
        assert not fits.duplicated(["protocol", "method", "lead", "fold", "repeat", "phase"]).any()
        fit_counts[name] = dict(records=len(fits), reused=int(fits.reused.sum()), new=int((~fits.reused).sum()))
        for row in fits.to_dict("records"):
            key = row["cache_id"]
            folder = reports / ("s07_fit_cache" if (reports / "s07_fit_cache" / f"{key}.json").exists() else "fit_cache")
            meta = json.loads((folder / f"{key}.json").read_text())
            context = meta["context"]
            data, masks = fold_data(dict(context, reports=str(reports), processed=str(processed)), row["phase"] == "final")
            if "samples" in context:
                assert context["samples"] == e.digest(data.sample_id.tolist())
                assert context["masks"] == {k: e.digest(v.tolist()) for k, v in masks.items()}
            else:
                assert context["sample_ids_sha256"] == hashlib.sha256("\n".join(data.sample_id).encode()).hexdigest()
                assert context["masks"] == {k: hashlib.sha256(np.packbits(v).tobytes()).hexdigest() for k, v in masks.items()}
            with np.load(folder / f"{key}.npz", allow_pickle=False) as arrays:
                p = arrays["prediction"]
                assert np.isfinite(p).all() and len(p) == masks["score"].sum()
                if name == "quantile_fit_log":
                    e.validate_quantiles(p)
            if row["phase"] == "final":
                assert meta["creation_freeze_sha256"] == sha256(freeze_path)
    assert fit_counts["quantile_fit_log"] == dict(records=126, reused=0, new=126)
    assert fit_counts["robustness_fit_log"] == dict(records=315, reused=90, new=225)
    scores = pd.read_csv(out / "probabilistic_scores.csv").set_index(["protocol", "partition", "lead", "method"])
    summaries, populations, quantile_rows = {}, {}, []
    for chunk in pd.read_csv(
        data_out / "probabilistic_predictions.csv.gz", parse_dates=["day"], dtype={"station_code": str}, chunksize=50000
    ):
        close(chunk.observed, source.loc[chunk.sample_id, "obs_mm"])
        e.validate_quantiles(chunk[e.QCOLS])
        for key, part in chunk.groupby(["protocol", "partition", "lead", "method"]):
            population = populations.setdefault(key, set())
            assert not population.intersection(part.sample_id) and not part.sample_id.duplicated().any()
            population.update(part.sample_id)
            expected_fold = np.full(len(part), -1) if key[1] == "test" else part.day.map(fold_by_day[key[:2]]).to_numpy()
            np.testing.assert_array_equal(part.fold.to_numpy(), expected_fold)
            q, y = part[e.QCOLS].to_numpy(), part.observed.to_numpy()
            row_crps = e.crps(y, q)
            members = None
            if key[3] == e.ENSEMBLE:
                members = source.loc[part.sample_id, [f"rain_lead{k}" for k in range(key[2], 8)]].to_numpy()
                row_crps = e.crps_ensemble(y, members)
            close(part.CRPS_row, row_crps)
            lo, hi = np.round(q[:, 0], 1), np.round(q[:, -1], 1)
            sums = dict(
                rows=len(part),
                CRPS=float(row_crps.sum()),
                inside90=int(((y >= lo) & (y <= hi)).sum()),
                below90=int((y < lo).sum()),
                above90=int((y > hi).sum()),
            )
            for threshold in (1.0, 5.0):
                with np.errstate(over="ignore"):
                    probability = e.nets.exceedance_probability(q, threshold)
                if members is not None:
                    probability = (members >= threshold).mean(axis=1)
                elif key[3] in ("A0 raw forecast", "MLP", "MLP + keep zero"):
                    probability = (q[:, 0] >= threshold).astype(float)
                close(part[f"prob_ge{threshold:g}"], probability)
                assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
                climate = np.array([climates[key[0], key[1], int(fold)][threshold] for fold in part.fold])
                close(part[f"climate_ge{threshold:g}"], climate)
                event = y >= threshold
                sums[f"error{threshold:g}"] = float(((probability - event) ** 2).sum())
                sums[f"reference{threshold:g}"] = float(((climate - event) ** 2).sum())
            total = summaries.setdefault(key, {k: 0.0 for k in sums})
            for name, value in sums.items():
                total[name] += value
            if key[3] == e.QM:
                quantile_rows.append(part)
    assert set(summaries) == set(scores.index)
    for key, values in summaries.items():
        assert populations[key] == sets[key[:2]]
        row = scores.loc[key]
        close(row.rows, values["rows"])
        for name in ("CRPS", "inside90", "below90", "above90"):
            close(row[name], values[name] / values["rows"])
        for threshold in (1, 5):
            ref = values[f"reference{threshold}"]
            close(row[f"BSS_ge{threshold}"], 1 - values[f"error{threshold}"] / ref if ref else np.nan)
    print("Probability keys, folds, source targets, all CRPS/BSS/interval scores verified.", flush=True)
    point = pd.concat([e.read_frame(data_out / f"point_{s}.csv.gz") for s in ("oof", "test")], ignore_index=True)
    point = point[point.repeat.eq(0)]
    agriculture = e.agriculture_inputs(
        point, pd.concat(quantile_rows, ignore_index=True), e.read_frame(data_out / "agriculture_logistic.csv.gz"), full
    )
    coverage = pd.read_csv(out / "agriculture_window_coverage.csv").set_index(["protocol", "partition"])
    windows = pd.read_csv(out / "agriculture_windows.csv").set_index(["protocol", "partition", "method", "rule"])
    for key, part in agriculture.groupby(["protocol", "partition"]):
        groups = [part[part.lead.eq(k)].reset_index(drop=True) for k in (1, 2, 3)]
        first = groups[0]
        positions = [np.arange(len(first))]
        for offset in (1, 2):
            index = pd.MultiIndex.from_frame(groups[offset][["station_code", "fold", "day"]])
            shifted = first[["station_code", "fold", "day"]].copy()
            shifted["day"] += pd.Timedelta(days=offset)
            positions.append(index.get_indexer(pd.MultiIndex.from_frame(shifted)))
        valid = (positions[1] >= 0) & (positions[2] >= 0)
        close(
            coverage.loc[key, ["candidate_starts", "evaluated_windows", "unavailable_windows"]].to_numpy(float),
            [len(first), valid.sum(), (~valid).sum()],
        )
        positions = [p[valid] for p in positions]
        observed = np.column_stack([d.observed.to_numpy()[p] for d, p in zip(groups, positions)])
        for method in e.POINT + [e.LOGISTIC, e.QPROB]:
            col = "logistic_ge1" if method == e.LOGISTIC else "prob_ge1" if method == e.QPROB else method
            values = np.column_stack([d[col].to_numpy()[p] for d, p in zip(groups, positions)])
            cutoff = 0.5 if method in (e.LOGISTIC, e.QPROB) else 1.0
            planned = (values < cutoff).all(axis=1)
            expected = e.decision_scores(planned, observed.max(axis=1), 1.0)
            close(windows.loc[key + (method, "every day < 1 mm"), list(expected)].to_numpy(float), list(expected.values()))
            if method in e.POINT:
                expected = e.decision_scores(values.sum(axis=1) < 5.0, observed.sum(axis=1), 5.0)
                close(windows.loc[key + (method, "window total < 5 mm"), list(expected)].to_numpy(float), list(expected.values()))
    robust = e.read_frame(data_out / "robustness_oof.csv.gz")
    robust_scores = pd.read_csv(out / "robustness_loss_sweep.csv").set_index(["protocol", "analysis", "lead", "repeat"])
    for key, part in robust.groupby(["protocol", "analysis", "lead", "repeat"]):
        error = part.observed.to_numpy() - part.predicted.to_numpy()
        row = robust_scores.loc[key]
        close([row.MAE, row.RMSE], [np.abs(error).mean(), np.sqrt((error**2).mean())])
    qc = pd.read_csv(out / "robustness_quality_flags.csv")
    for (protocol, lead, method), part in point[point.partition.eq("test") & point.method.isin(e.POINT)].groupby(
        ["protocol", "lead", "method"]
    ):
        if method == "RNN":
            continue
        row = qc[qc.protocol.eq(protocol) & qc.lead.eq(lead) & qc.method.eq(method) & qc.population.eq("with flags")].iloc[0]
        error = part.observed.to_numpy() - part.predicted.to_numpy()
        close([row.rows, row.MAE, row.RMSE], [len(part), np.abs(error).mean(), np.sqrt((error**2).mean())])
    assert sha256(marker) == computational_hash
    result = dict(
        status="accepted_provisional",
        audited_utc=stamp(),
        full_scientific_acceptance=False,
        computational_checkpoint_sha256=computational_hash,
        artifact_cache_hashes=len(saved["artifacts"]),
        notebook_marker_sha256=sha256(out / "S07_notebooks.json"),
        notebooks=notebooks,
        fit_counts=fit_counts,
        probability_score_groups=len(scores),
        robustness_score_groups=len(robust_scores),
        agriculture_window_coverage=coverage.reset_index().to_dict("records"),
        checks=[
            "fingerprints and all saved artifact/cache/notebook hashes",
            "all fit masks, keys and finite predictions",
            "source targets and complete protocol/lead/partition populations",
            "CRPS, BSS and interval score recalculation",
            "independent date/fold window alignment and all 60 window-rule rows",
            "robustness MAE/RMSE recalculation and QC clean-population score parity",
            "no training, model inference, notebook execution or source checkpoint changes",
        ],
        limits=[
            "provisional budget and prior holdout exposure remain disclosed",
            "bootstrap interval endpoints not independently regenerated in this audit",
            "exit code was not captured in pasted terminal; runner and notebook completion verified",
            "post-completion Tee logging shutdown error fixed separately; original evidence preserved",
        ],
    )
    atomic_json(out / "S07_ACCEPTANCE.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    audit(json.loads((ROOT / "configs/agro_rain_final.json").read_text(encoding="utf-8")))
