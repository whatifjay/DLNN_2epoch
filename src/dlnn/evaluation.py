"""S07: the original probabilistic, agricultural and robustness analyses on frozen revised protocols.

Numerical work runs only through the user's standalone runner. S06 code/caches are immutable.
"""

import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice

import numpy as np
import pandas as pd

from dlnn import nets
from dlnn.bootstrap import DayBootstrap, interval
from dlnn.experiments import configure_cpu, point_arrays, screen_inputs
from dlnn.paths import ROOT, revision_paths
from dlnn.rain import (
    amount_baselines,
    amount_scores,
    decision_scores,
    fit_logistic,
    linear_residual,
    model_inputs,
    predict_logistic,
    season,
    seeps,
    seeps_climate,
    static_inputs,
)
from dlnn.revision import sha256, write_csv
from dlnn.training import (
    atomic_json,
    build_point,
    common_identity,
    fold_data,
    run_point_job,
    runner_lock,
    s06_controls,
    s06_marker,
    s06_outputs,
    selected_jobs,
    selected_protocols,
    stamp,
)

QCOLS = [f"q{t:.2f}" for t in nets.QUANTILES]
EDGES = [0, 0.3, 1, 2, 4, 7, 12, 20, 35]
POINT = ["A0 raw forecast", "A2 linear regression on the residual", "MLP", "RNN"]
QM, DRESSED, LOOKUP, ENSEMBLE = "quantile MLP", "dressed MLP", "lookup distribution", "lagged raw ensemble"
LOGISTIC, QPROB = "logistic P(rain)", "quantile MLP P(rain)"


def read_frame(path):
    return pd.read_csv(path, parse_dates=["day"], dtype={"station_code": str}, low_memory=False)


def paths_for(config):
    reports, processed = revision_paths(config["run_id"])
    out, data_out = s06_outputs(config, reports, processed)
    return reports, processed, out, data_out


def repeats(config):
    return 1 if s06_controls(config)["profile"] == "proof_of_concept" else config["training"]["quantile_repeats"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def freeze(path, content):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != content:
            raise RuntimeError(f"Incompatible S07 freeze: {path.name}; preserve and inspect")
    else:
        atomic_json(path, content)


def validate_quantiles(q):
    q = np.asarray(q, float)
    if q.ndim != 2 or q.shape[1] != len(QCOLS) or not np.isfinite(q).all() or (q < 0).any() or (np.diff(q) < -1e-8).any():
        raise ValueError("Expected finite, nonnegative, noncrossing 19-quantile rows")
    return q


def crps(y, q):
    q = validate_quantiles(q)
    error = np.asarray(y)[:, None] - q
    tau = np.asarray(nets.QUANTILES)
    return 2 * np.maximum(tau * error, (tau - 1) * error).mean(axis=1)


def crps_ensemble(y, x):
    x = np.asarray(x, float)
    return np.abs(x - np.asarray(y)[:, None]).mean(axis=1) - 0.5 * np.abs(x[:, :, None] - x[:, None, :]).mean((1, 2))


def lookup_quantiles(fit_amount, fit_region, fit_observed, amount, region):
    """Original amount-bin x train-regional-tercile distribution; empty cells use train climatology."""
    inputs = [np.asarray(v, float) for v in (fit_amount, fit_region, fit_observed, amount, region)]
    if not len(inputs[0]) or not all(np.isfinite(v).all() for v in inputs):
        raise ValueError("Lookup requires finite fitting and scoring data")
    fa, fr, y, a, r = inputs
    cuts = np.quantile(fr, [1 / 3, 2 / 3])
    fit_cell = np.searchsorted(EDGES, fa, side="left") * 3 + np.searchsorted(cuts, fr, side="right")
    cell = np.searchsorted(EDGES, a, side="left") * 3 + np.searchsorted(cuts, r, side="right")
    table = pd.Series(y).groupby(fit_cell).quantile(nets.QUANTILES).unstack()
    out = table.reindex(cell).to_numpy(copy=True)
    out[np.isnan(out).any(axis=1)] = np.quantile(y, nets.QUANTILES)
    return validate_quantiles(out)


def paired_interval(days, values, total=False):
    """Use actual calendar dates, never compress gaps into adjacent days/weeks."""
    days, values = np.asarray(days), np.asarray(values, float)
    valid = np.isfinite(values)
    days, values = days[valid], values[valid]
    result = {"rows": len(values), "difference": float(values.sum() if total else values.mean()) if len(values) else np.nan}
    for label, block in [("days", 1), ("weeks", 7)]:
        count = (
            len(
                np.unique(
                    (days.astype("datetime64[D]").astype("int64") - days.astype("datetime64[D]").astype("int64").min()) // block
                )
            )
            if len(days)
            else 0
        )
        result[f"blocks_{label}"] = count
        if count < 2:
            result.update({f"low_{label}": np.nan, f"high_{label}": np.nan})
        else:
            boot = DayBootstrap(days, block_days=block)
            _, draws = boot.total(values) if total else boot.mean(values)
            lo, hi = interval(draws)
            result.update({f"low_{label}": float(lo), f"high_{label}": float(hi)})
    result["reason"] = (
        "fewer than two actual calendar blocks for an interval"
        if any(result[f"blocks_{s}"] < 2 for s in ("days", "weeks"))
        else ""
    )
    return result


def job_base(config, reports, processed, protocol, identifier, lead, fold):
    return dict(
        config_id=identifier,
        protocol=protocol,
        lead=lead,
        fold=fold,
        reports=str(reports),
        processed=str(processed),
        training=config["training"],
        identity=common_identity(reports, processed),
        cutoff=config["extreme_cutoff_mm"],
    )


def quantile_jobs(config, reports, processed, selection, final=False, epochs=None):
    jobs = []
    _, _, out, _ = paths_for(config)
    for protocol, identifier in selected_protocols(reports).items():
        architecture = {k: v for k, v in selection["architectures"][protocol]["MLP"].items() if k != "loss"}
        for lead in config["leads"]:
            for repeat in range(repeats(config)):
                for fold in range(s06_controls(config)["final_members"] if final else 5):
                    job = job_base(config, reports, processed, protocol, identifier, lead, fold)
                    job.update(
                        kind="quantile",
                        family="MLP",
                        method=QM,
                        repeat=repeat,
                        architecture=architecture,
                        seed=100 * lead + 1000 * repeat + fold,
                        phase="final" if final else "oof",
                        exclude_extremes=selection["extreme_policy"][protocol]["exclude_extremes"],
                        output_reports=str(out),
                    )
                    if final:
                        job.update(epochs=epochs[(protocol, lead, repeat)], freeze_sha256=sha256(out / "quantile_selection.json"))
                    jobs.append(job)
    return jobs


def custom_fit(job):
    """Quantile or LR-schedule fit with an atomic verified cache, inner stopping and fresh refit."""
    configure_cpu()
    reports = ROOT / job["reports"]
    final = job["phase"] == "final"
    if final:
        freeze_path = ROOT / job["output_reports"] / "quantile_selection.json"
        if sha256(freeze_path) != job["freeze_sha256"]:
            raise RuntimeError("Quantile test inference requires the unchanged pre-test freeze")
    data, masks = fold_data(job, final)
    context = {k: v for k, v in job.items() if k not in ("reports", "processed", "output_reports", "freeze_sha256")}
    context.update(
        code_sha256=sha256(ROOT / "src/dlnn/evaluation.py"),
        dependencies={
            name: sha256(ROOT / f"src/dlnn/{name}.py") for name in ("training", "experiments", "nets", "rain", "validation")
        },
        environment=sha256(reports / "environment.json"),
        samples=digest(data.sample_id.tolist()),
        masks={k: digest(v.tolist()) for k, v in masks.items()},
    )
    key = digest(context)
    cache = reports / "s07_fit_cache"
    cache.mkdir(exist_ok=True)
    meta_path, arrays_path = cache / f"{key}.json", cache / f"{key}.npz"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["context"] != context or not arrays_path.exists() or sha256(arrays_path) != meta["sha256"]:
            raise RuntimeError(f"Corrupt/incompatible S07 fit cache: {key}")
        with np.load(arrays_path, allow_pickle=False) as z:
            prediction = z["prediction"]
        if not np.isfinite(prediction).all() or len(prediction) != masks["score"].sum():
            raise RuntimeError(f"Invalid S07 cached predictions: {key}")
        if job["kind"] == "quantile":
            validate_quantiles(prediction)
        return data, masks, prediction, dict(meta["fit"], cache_id=key, reused=True)
    import keras

    started = time.perf_counter()
    try:
        values = point_arrays(data, "MLP", job["lead"])
        quantile = job["kind"] == "quantile"
        target = (
            np.log1p(data.obs_mm.to_numpy("float32"))
            if quantile
            else (data.obs_mm - data[f"rain_lead{job['lead']}"]).to_numpy("float32")
        )

        def build(mask):
            if quantile:
                return nets.build_quantile_mlp(
                    values[mask], **job["architecture"], l2=job["training"]["l2"], learning_rate=job["training"]["learning_rate"]
                )
            return build_point(values[mask], "MLP", job["architecture"], job["training"])

        keras.backend.clear_session()
        nets.set_seed(job["seed"])
        fit = {}
        if final:
            best = job["epochs"]
        else:
            probe = build(masks["inner_fit"])
            rates = []
            callbacks = (
                [
                    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
                    keras.callbacks.LambdaCallback(
                        on_epoch_begin=lambda epoch, logs: rates.append(float(probe.optimizer.learning_rate.numpy()))
                    ),
                ]
                if job["kind"] == "schedule"
                else []
            )
            best, history = nets.fit_early_stopping(
                probe,
                values[masks["inner_fit"]],
                target[masks["inner_fit"]],
                values[masks["inner_stop"]],
                target[masks["inner_stop"]],
                max_epochs=job["training"]["max_epochs"],
                patience=job["training"]["patience"],
                batch_size=job["training"]["batch_size"],
                return_history=True,
                extra_callbacks=callbacks,
            )
            if not all(np.isfinite(history[k]).all() for k in ("loss", "val_loss")):
                raise RuntimeError("Nonfinite S07 stopping history")
            fit["history"] = history
            # Preserve the measured LR trajectory on the fresh refit, without scored-row callbacks.
            rates = rates[:best]
            if job["kind"] == "schedule":
                fit["learning_rates"] = rates
            del probe
            keras.backend.clear_session()
            nets.set_seed(job["seed"])
        model = build(masks["train"])
        callbacks = (
            [keras.callbacks.LearningRateScheduler(lambda epoch: float(rates[epoch]))] if job["kind"] == "schedule" else []
        )
        train_start = time.perf_counter()
        h = model.fit(
            values[masks["train"]],
            target[masks["train"]],
            epochs=best,
            batch_size=job["training"]["batch_size"],
            verbose=0,
            callbacks=callbacks,
        )
        if not np.isfinite(h.history["loss"]).all():
            raise RuntimeError("Nonfinite S07 refit loss")
        fit["refit_seconds"] = time.perf_counter() - train_start
        inference_start = time.perf_counter()
        if quantile:
            prediction = np.expm1(np.maximum(0, nets.predict_quantiles(model, values[masks["score"]])))
            validate_quantiles(prediction)
        else:
            prediction = np.maximum(
                0, data.loc[masks["score"], f"rain_lead{job['lead']}"].to_numpy() + nets.predict(model, values[masks["score"]])
            )
        if not np.isfinite(prediction).all():
            raise RuntimeError("Nonfinite S07 inference")
        fit.update(
            best_epoch=int(best),
            inference_seconds=time.perf_counter() - inference_start,
            wall_seconds=time.perf_counter() - started,
            trainable_parameters=int(sum(np.prod(v.shape) for v in model.trainable_weights)),
            mask_rows={k: int(v.sum()) for k, v in masks.items()},
        )
        temporary = cache / f"{key}.partial.npz"
        np.savez_compressed(temporary, prediction=prediction)
        os.replace(temporary, arrays_path)
        metadata = dict(context=context, fit=fit, sha256=sha256(arrays_path))
        if final:
            metadata["creation_freeze_sha256"] = job["freeze_sha256"]
        atomic_json(meta_path, metadata)
        del model
        keras.backend.clear_session()
        return data, masks, prediction, dict(fit, cache_id=key, reused=False)
    except BaseException:
        with (ROOT / job["output_reports"] / "s07_failures.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(recorded_utc=stamp(), job=job, traceback=traceback.format_exc())) + "\n")
        raise


def run_job(job):
    if job["kind"] == "point":
        part, record, _ = run_point_job({k: v for k, v in job.items() if k not in ("kind", "output_reports", "section")})
        return part, record
    data, masks, prediction, record = custom_fit(job)
    part = data.loc[masks["score"], ["sample_id", "station_code", "day", "obs_mm", "imputed_day", "extreme"]].copy()
    part = part.rename(columns={"obs_mm": "observed"})
    for name in ("protocol", "config_id", "lead", "fold", "repeat", "seed", "method"):
        part[name] = job[name]
    part["partition"] = "test" if job["phase"] == "final" else "validation"
    if job["kind"] == "quantile":
        part[QCOLS] = prediction
    else:
        part["predicted"] = prediction
        part["raw"] = data.loc[masks["score"], f"rain_lead{job['lead']}"].to_numpy()
    return part.reset_index(drop=True), record


def worker_start(reports):
    global _worker_lock, _worker_log
    _worker_lock = runner_lock(ROOT / reports, worker=True)
    _worker_log = (ROOT / reports / f"S07_worker_{os.getpid()}.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _worker_log


def collect(jobs, config, out):
    if not jobs:
        return [], []
    workers = config["compute"]["workers"]
    if workers not in (1, 2):
        raise ValueError("Preserve the one/two-worker hardware contract")
    frames, records = [], []

    def consume(job, result):
        part, record = result
        if "section" in job:
            part["analysis"] = job["section"]
            record["analysis"] = job["section"]
        frames.append(part)
        record.update({k: job[k] for k in ("protocol", "method", "lead", "fold", "repeat", "seed", "phase")})
        records.append(record)
        with (out / "s07_progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(recorded_utc=stamp(), **record)) + "\n")
        print(
            f"S07 {job['method']} {len(records)}/{len(jobs)} {job['protocol']} "
            f"lead{job['lead']} fold/member{job['fold']} reused={record['reused']}",
            flush=True,
        )

    if workers == 1:
        for job in jobs:
            consume(job, run_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=worker_start, initargs=(jobs[0]["reports"],)) as pool:
            iterator = iter(jobs)
            pending = {pool.submit(run_job, job): job for job in islice(iterator, workers)}
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    job = pending.pop(future)
                    consume(job, future.result())
                    job = next(iterator, None)
                    if job is not None:
                        pending[pool.submit(run_job, job)] = job
    return frames, records


def mean_quantiles(frames):
    frame = pd.concat(frames, ignore_index=True)
    keys = ["protocol", "config_id", "partition", "sample_id", "station_code", "day", "lead", "method"]
    truth = frame.groupby(keys, dropna=False)[["observed", "imputed_day", "extreme"]].first()
    q = frame.groupby(keys, dropna=False)[QCOLS].mean()
    folds = frame.groupby(keys, dropna=False).fold.nunique()
    if frame.partition.eq("validation").all() and not folds.eq(1).all():
        raise RuntimeError("OOF quantile repetitions disagree on folds")
    result = truth.join(q).reset_index()
    assignment = frame.drop_duplicates(keys).set_index(keys).fold
    result["fold"] = assignment.loc[pd.MultiIndex.from_frame(result[keys])].to_numpy()
    if result.partition.eq("test").all():
        result["fold"] = -1
    validate_quantiles(result[QCOLS])
    return result


def probabilistic_stage(config, reports, processed, out, data_out):
    selection = json.loads((out / "point_selection.json").read_text())
    jobs = quantile_jobs(config, reports, processed, selection)
    frames, records = collect(jobs, config, out)
    val_q = mean_quantiles(frames)
    epochs = {
        key: max(1, int(part.best_epoch.median())) for key, part in pd.DataFrame(records).groupby(["protocol", "lead", "repeat"])
    }
    freeze(
        out / "quantile_selection.json",
        dict(
            source_point_selection_sha256=sha256(out / "point_selection.json"),
            architecture_rule="S06 selected MLP hidden architecture; pinball log1p amount, no new grid",
            quantiles=list(nets.QUANTILES),
            repeats=repeats(config),
            members=s06_controls(config)["final_members"],
            epochs=[dict(protocol=k[0], lead=int(k[1]), repeat=int(k[2]), epochs=v) for k, v in sorted(epochs.items())],
            holdout_scores_accessed_for_selection=False,
            thresholds=[1.0, 5.0],
            probability_cutoff=0.5,
            extreme_policy=selection["extreme_policy"],
        ),
    )
    test_frames, final_records = collect(quantile_jobs(config, reports, processed, selection, True, epochs), config, out)
    test_q = mean_quantiles(test_frames)
    write_csv(pd.DataFrame(records + final_records), out / "quantile_fit_log.csv")
    point = pd.concat([read_frame(data_out / f"point_{s}.csv.gz") for s in ("oof", "test")], ignore_index=True)
    point = point[point.repeat.eq(0)]
    calibration = read_frame(data_out / "point_calibration.csv.gz")
    distributions, support, summary = [], [], []
    for (protocol, lead, partition, fold), part in pd.concat([val_q, test_q]).groupby(["protocol", "lead", "partition", "fold"]):
        job = job_base(config, reports, processed, protocol, selected_protocols(reports)[protocol], int(lead), int(fold))
        job.update(phase="final" if partition == "test" else "oof")
        data, masks = fold_data(job, partition == "test")
        score = data.loc[masks["score"]].set_index("sample_id").loc[part.sample_id]
        train = data.loc[masks["train"]]
        region = f"rain_lead{lead}_region"
        q = part[QCOLS].to_numpy()
        base = part.drop(columns=QCOLS).copy()
        candidates = {
            QM: q,
            LOOKUP: lookup_quantiles(
                train[f"rain_lead{lead}"], train[region], train.obs_mm, score[f"rain_lead{lead}"], score[region]
            ),
        }
        main = "MLP_" + selection["architectures"][protocol]["MLP"]["loss"]
        source = point[
            point.protocol.eq(protocol) & point.lead.eq(lead) & point.method.eq("MLP") & point.partition.eq("validation")
        ]
        if partition == "validation":
            # Other OOF folds can contain this scored fold's labels (and future B labels).
            # Use this fold's pre-existing internal stopping predictions, never other-fold labels.
            source = calibration[
                calibration.protocol.eq(protocol)
                & calibration.lead.eq(lead)
                & calibration.method.eq(main)
                & calibration.fold.eq(fold)
            ]
            if not set(source.sample_id).issubset(set(train.sample_id)):
                raise RuntimeError("Dressing calibration escaped this outer fitting population")
        else:
            source = source[source.sample_id.isin(train.sample_id)]
        if not len(source) or set(source.day) & set(score.day):
            raise RuntimeError("Dressing requires isolated training/cross-fitted calibration rows")
        source_region = train.set_index("sample_id").loc[source.sample_id, region]
        target_point = point[point.protocol.eq(protocol) & point.lead.eq(lead) & point.partition.eq(partition)]
        mlp = target_point[target_point.method.eq("MLP")].set_index("sample_id").loc[part.sample_id].predicted.to_numpy()
        candidates[DRESSED] = lookup_quantiles(source.predicted, source_region, source.observed, mlp, score[region])
        members = score[[f"rain_lead{j}" for j in range(int(lead), 8)]].to_numpy()
        candidates[ENSEMBLE] = np.quantile(members, nets.QUANTILES, axis=1).T
        for method in ("A0 raw forecast", "MLP", "MLP + keep zero"):
            saved = target_point[target_point.method.eq(method)]
            if not len(saved):
                continue
            p = saved.set_index("sample_id").loc[part.sample_id].predicted.to_numpy()
            candidates[method] = np.repeat(p[:, None], len(QCOLS), axis=1)
        climate = seeps_climate(train.station_code, season(train.day), train.obs_mm).reindex(
            pd.MultiIndex.from_arrays([score.station_code.to_numpy(), season(score.day)])
        )
        for method, quantiles in candidates.items():
            frame = base.copy()
            frame["method"] = method
            frame[QCOLS] = validate_quantiles(quantiles)
            frame["CRPS_row"] = crps_ensemble(base.observed, members) if method == ENSEMBLE else crps(base.observed, quantiles)
            for threshold in (1.0, 5.0):
                probability = nets.exceedance_probability(quantiles, threshold)
                if method == ENSEMBLE:
                    probability = (members >= threshold).mean(axis=1)
                elif method in ("A0 raw forecast", "MLP", "MLP + keep zero"):
                    probability = (quantiles[:, 0] >= threshold).astype(float)
                if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                    raise RuntimeError("Probability outside [0,1]")
                frame[f"prob_ge{threshold:g}"] = probability
                frame[f"climate_ge{threshold:g}"] = (train.obs_mm >= threshold).mean()
            distributions.append(frame)
            if method == QM:
                for label, p in [("median", quantiles[:, 9]), ("mean of quantiles", quantiles.mean(axis=1))]:
                    sc = seeps(base.observed, p, climate.p1, climate.t2)
                    summary.append(
                        dict(
                            protocol=protocol,
                            partition=partition,
                            fold=fold,
                            lead=lead,
                            summary=label,
                            **amount_scores(base.observed, p),
                            rainfall_ratio=float(p.sum() / base.observed.sum()) if base.observed.sum() else np.nan,
                            SEEPS=float(np.nanmean(sc)) if np.isfinite(sc).any() else np.nan,
                            seeps_rows=int(np.isfinite(sc).sum()),
                        )
                    )
        support.append(
            dict(
                protocol=protocol,
                partition=partition,
                lead=lead,
                fold=fold,
                scored_rows=len(score),
                dressing_rows=len(source),
                dressing_source="internal stopping (epoch selection optimism)"
                if partition == "validation"
                else "development OOF (B warm-up unavailable)",
                train_rows=len(train),
            )
        )
    result = pd.concat(distributions, ignore_index=True)
    write_csv(result, data_out / "probabilistic_predictions.csv.gz")
    write_csv(pd.DataFrame(support), out / "probabilistic_support.csv")
    write_csv(pd.DataFrame(summary), out / "quantile_point_summary.csv")
    probability_tables(result, out)
    return [
        "quantile_selection.json",
        "quantile_fit_log.csv",
        "probabilistic_support.csv",
        "quantile_point_summary.csv",
        "probabilistic_scores.csv",
        "probabilistic_comparisons.csv",
        "quantile_reliability.csv",
        "probability_reliability.csv",
    ], ["probabilistic_predictions.csv.gz"]


def probability_tables(frame, out):
    scores, comparisons, reliability, bins = [], [], [], []
    for key, part in frame.groupby(["protocol", "partition", "lead", "method"]):
        row = dict(zip(["protocol", "partition", "lead", "method"], key))
        q, y = part[QCOLS].to_numpy(), part.observed.to_numpy()
        lo, hi = np.round(q[:, 0], 1), np.round(q[:, -1], 1)
        row.update(
            rows=len(part),
            CRPS=float(part.CRPS_row.mean()),
            inside90=float(((y >= lo) & (y <= hi)).mean()),
            below90=float((y < lo).mean()),
            above90=float((y > hi).mean()),
        )
        for threshold in (1.0, 5.0):
            p, c, event = part[f"prob_ge{threshold:g}"].to_numpy(), part[f"climate_ge{threshold:g}"].to_numpy(), y >= threshold
            ref = np.mean((c - event) ** 2)
            row[f"BSS_ge{threshold:g}"] = 1 - np.mean((p - event) ** 2) / ref if ref else np.nan
            row[f"mean_P_ge{threshold:g}"], row[f"observed_ge{threshold:g}"] = float(p.mean()), float(event.mean())
            for number in range(10):
                mask = (p >= number / 10) & (p < (number + 1) / 10 if number < 9 else p <= 1)
                bins.append(
                    dict(
                        **dict(zip(["protocol", "partition", "lead", "method"], key)),
                        threshold=threshold,
                        bin=number,
                        rows=int(mask.sum()),
                        mean_probability=float(p[mask].mean()) if mask.any() else np.nan,
                        observed_frequency=float(event[mask].mean()) if mask.any() else np.nan,
                        reason="" if mask.any() else "empty probability bin",
                    )
                )
        row["reason"] = "zero climatology Brier denominator" if any(pd.isna(v) for v in row.values()) else ""
        scores.append(row)
        for i, tau in enumerate(nets.QUANTILES):
            reliability.append(
                dict(
                    protocol=key[0],
                    partition=key[1],
                    lead=key[2],
                    method=key[3],
                    tau=tau,
                    rows=len(part),
                    observed_below=float((y <= q[:, i]).mean()),
                )
            )
    for key, part in frame.groupby(["protocol", "partition", "lead"]):
        pivot = part.pivot(index="sample_id", columns="method", values="CRPS_row")
        days = part.drop_duplicates("sample_id").set_index("sample_id").loc[pivot.index].day
        for method in pivot:
            if method != QM:
                comparisons.append(
                    dict(
                        protocol=key[0],
                        partition=key[1],
                        lead=key[2],
                        left=QM,
                        right=method,
                        **paired_interval(days, pivot[QM] - pivot[method]),
                    )
                )
    for name, rows in [
        ("probabilistic_scores", scores),
        ("probabilistic_comparisons", comparisons),
        ("quantile_reliability", reliability),
        ("probability_reliability", bins),
    ]:
        write_csv(pd.DataFrame(rows), out / f"{name}.csv")


def plan_n_driest(score, n, seed=0):
    score = np.asarray(score, float)
    if not np.isfinite(score).all() or not 0 <= n <= len(score):
        raise ValueError("Ranking requires finite scores and a valid planned count")
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), score))
    accepted = np.zeros(len(score), bool)
    accepted[order[:n]] = True
    return accepted


def window_rows(frame):
    """One common-issue window: lead1 at D, lead2 at D+1, lead3 at D+2, same partition/fold."""
    keys = ["protocol", "partition", "fold", "station_code", "day"]
    base = frame[frame.lead.eq(1)].copy().reset_index(drop=True)
    if base.duplicated(keys).any():
        raise ValueError("Duplicate agriculture keys")
    result = base.copy()
    for offset in (1, 2):
        following = frame[frame.lead.eq(offset + 1)].copy()
        following["day"] -= pd.Timedelta(days=offset)
        result = result.merge(following, on=keys, suffixes=("", f"_d{offset}"), validate="one_to_one", how="inner")
    return result, dict(
        candidate_starts=len(base),
        evaluated_windows=len(result),
        unavailable_windows=len(base) - len(result),
        reason="missing consecutive dates/predictions or partition/fold boundary",
    )


def logistic_predictions(config, reports, processed):
    frames = []
    for protocol, identifier in selected_protocols(reports).items():
        for lead in config["leads"]:
            for fold in range(6):
                final = fold == 5
                job = job_base(config, reports, processed, protocol, identifier, lead, -1 if final else fold)
                data, masks = fold_data(job, final)
                train, score = masks["train"], masks["score"]
                x = model_inputs(data, lead, include_temperature=False, strict_missing=True)
                z = ((x - x[train].mean()) / x[train].std().replace(0, 1)).to_numpy()
                part = data.loc[score, ["sample_id", "station_code", "day"]].copy()
                part["protocol"], part["lead"], part["fold"] = protocol, lead, -1 if final else fold
                part["partition"] = "test" if final else "validation"
                for threshold in (1.0, 5.0):
                    y = (data.loc[train, "obs_mm"] >= threshold).to_numpy(float)
                    part[f"logistic_ge{threshold:g}"] = predict_logistic(fit_logistic(z[train], y), z[score])
                    part[f"climate_ge{threshold:g}"] = y.mean()
                frames.append(part)
    return pd.concat(frames, ignore_index=True)


def agriculture_inputs(point, probabilities, logistic, full):
    keys = ["protocol", "partition", "sample_id", "lead"]
    p = point[point.repeat.eq(0) & point.method.isin(POINT)]
    if p.duplicated(keys + ["method"]).any():
        raise ValueError("Duplicate point predictions")
    pivot = p.pivot(index=keys, columns="method", values="predicted")
    if not set(POINT).issubset(pivot.columns) or pivot[POINT].isna().any().any():
        raise ValueError("Agriculture requires matching saved point-model populations")
    base = p[p.method.eq("MLP")].drop(columns=["method", "predicted"]).set_index(keys)
    base = base.join(pivot, validate="one_to_one").reset_index()
    q = probabilities[probabilities.method.eq(QM)].copy()
    q["qmean"] = q[QCOLS].mean(axis=1)
    base = base.merge(q[keys + ["prob_ge1", "prob_ge5", "qmean"]], on=keys, how="left", validate="one_to_one")
    base = base.merge(
        logistic[keys + ["logistic_ge1", "logistic_ge5", "climate_ge1", "climate_ge5"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    columns = [f"rain_lead{k}" for k in range(1, 8)] + ["rain_lead3_region"]
    base = base.merge(full[["sample_id"] + columns], on="sample_id", validate="many_to_one")
    if not np.isfinite(base[POINT + ["prob_ge1", "prob_ge5", "logistic_ge1", "logistic_ge5"]]).all().all():
        raise ValueError("Unavailable OOF probabilities must be excluded by keys, never filled")
    return base.sort_values(["protocol", "partition", "station_code", "day", "lead"]).reset_index(drop=True)


def agriculture_stage(config, reports, processed, out, data_out):
    full, _ = screen_inputs(str(processed), str(reports))
    point = pd.concat([read_frame(data_out / f"point_{s}.csv.gz") for s in ("oof", "test")], ignore_index=True)
    probabilities = read_frame(data_out / "probabilistic_predictions.csv.gz")
    logistic = logistic_predictions(config, reports, processed)
    write_csv(logistic, data_out / "agriculture_logistic.csv.gz")
    frame = agriculture_inputs(point, probabilities, logistic, full)
    rows, matched, trades, windows, coverage, policy, triggers, brier, reliability = [], [], [], [], [], [], [], [], []
    for (protocol, partition, lead), part in frame.groupby(["protocol", "partition", "lead"]):
        for threshold in (1.0, 5.0):
            scores = {m: part[m].to_numpy() for m in POINT}
            scores.update(
                {
                    LOGISTIC: part[f"logistic_ge{threshold:g}"].to_numpy(),
                    QPROB: part[f"prob_ge{threshold:g}"].to_numpy() + 1e-6 * part.qmean.to_numpy(),
                }
            )
            base = part[POINT[0]].to_numpy() < threshold
            event = part.observed.to_numpy() >= threshold
            for method, score in scores.items():
                cutoff = 0.5 if method in (LOGISTIC, QPROB) else threshold
                natural_score = part[f"prob_ge{threshold:g}"].to_numpy() if method == QPROB else score
                rows.append(
                    dict(
                        protocol=protocol,
                        partition=partition,
                        lead=lead,
                        threshold=threshold,
                        method=method,
                        **decision_scores(natural_score < cutoff, part.observed, threshold),
                    )
                )
                accepted = plan_n_driest(score, int(base.sum()))
                matched.append(
                    dict(
                        protocol=protocol,
                        partition=partition,
                        lead=lead,
                        threshold=threshold,
                        method=method,
                        planned=int(base.sum()),
                        **paired_interval(part.day, (accepted & event).astype(float) - (base & event), total=True),
                    )
                )
                # The original curve visits every planned count between 30% and95%.
                order = np.lexsort((np.random.default_rng(0).random(len(score)), score))
                rain = event[order].cumsum()
                usable = int((~event).sum())
                for n in range(int(0.3 * len(part)) + 1, int(np.ceil(0.95 * len(part)))):
                    trades.append(
                        dict(
                            protocol=protocol,
                            partition=partition,
                            lead=lead,
                            threshold=threshold,
                            method=method,
                            planned=n,
                            planned_fraction=n / len(part),
                            rain_affected_planned=int(rain[n - 1]),
                            usable_excluded=int(usable - (n - rain[n - 1])),
                        )
                    )
                if method in (LOGISTIC, QPROB):
                    prob = natural_score
                    ref = np.mean((part[f"climate_ge{threshold:g}"].to_numpy() - event) ** 2)
                    brier.append(
                        dict(
                            protocol=protocol,
                            partition=partition,
                            lead=lead,
                            threshold=threshold,
                            method=method,
                            BSS=1 - np.mean((prob - event) ** 2) / ref if ref else np.nan,
                            rows=len(part),
                            mean_probability=float(prob.mean()),
                            observed_frequency=float(event.mean()),
                            reason="" if ref else "zero climatology Brier denominator",
                        )
                    )
                    for number in range(10):
                        mask = (prob >= number / 10) & (prob < (number + 1) / 10 if number < 9 else prob <= 1)
                        reliability.append(
                            dict(
                                protocol=protocol,
                                partition=partition,
                                lead=lead,
                                threshold=threshold,
                                method=method,
                                bin=number,
                                rows=int(mask.sum()),
                                mean_probability=float(prob[mask].mean()) if mask.any() else np.nan,
                                observed_frequency=float(event[mask].mean()) if mask.any() else np.nan,
                                reason="" if mask.any() else "empty probability bin",
                            )
                        )
    for (protocol, partition), part in frame.groupby(["protocol", "partition"]):
        window, counts = window_rows(part)
        coverage.append(dict(protocol=protocol, partition=partition, **counts))
        if len(window):
            observed = np.column_stack([window[f"observed{s}"] for s in ("", "_d1", "_d2")])
            for method in POINT + [LOGISTIC, QPROB]:
                col = "logistic_ge1" if method == LOGISTIC else "prob_ge1" if method == QPROB else method
                values = np.column_stack([window[f"{col}{s}"] for s in ("", "_d1", "_d2")])
                cutoff = 0.5 if method in (LOGISTIC, QPROB) else 1.0
                windows.append(
                    dict(
                        protocol=protocol,
                        partition=partition,
                        method=method,
                        rule="every day < 1 mm",
                        **decision_scores((values < cutoff).all(axis=1), observed.max(axis=1), 1.0),
                    )
                )
                if method in POINT:
                    windows.append(
                        dict(
                            protocol=protocol,
                            partition=partition,
                            method=method,
                            rule="window total < 5 mm",
                            **decision_scores(values.sum(axis=1) < 5.0, observed.sum(axis=1), 5.0),
                        )
                    )
        p, t = confirm_later(part)
        policy.extend(dict(protocol=protocol, partition=partition, **r) for r in p)
        triggers.extend(dict(protocol=protocol, partition=partition, **r) for r in t)
    outputs = [
        ("agriculture_daily", rows),
        ("agriculture_matched", matched),
        ("agriculture_tradeoffs", trades),
        ("agriculture_windows", windows),
        ("agriculture_window_coverage", coverage),
        ("agriculture_policies", policy),
        ("agriculture_triggers", triggers),
        ("agriculture_brier", brier),
        ("agriculture_reliability", reliability),
    ]
    for name, result in outputs:
        write_csv(pd.DataFrame(result), out / f"{name}.csv")
    return [name + ".csv" for name, _ in outputs], ["agriculture_logistic.csv.gz"]


def confirm_later(frame):
    """Original lead3/lead1 policy and six deferred-day triggers, evaluated on common keyed rows."""
    part = frame[frame.lead.eq(3)].copy()
    one = frame[frame.lead.eq(1)].set_index("sample_id")
    part = part[part.sample_id.isin(one.index)].sort_values(["station_code", "day"])
    one = one.loc[part.sample_id]
    if not np.array_equal(part.fold.to_numpy(), one.fold.to_numpy()):
        raise ValueError("Confirm-later leads disagree on OOF fold")
    y = part.observed.to_numpy()
    wet_before = (part[[f"rain_lead{j}" for j in range(4, 8)]].to_numpy() >= 1).any(axis=1)
    policies, triggers = [], []
    for method in ("A0 raw forecast", "MLP"):
        dry3, dry1 = part[method].to_numpy() < 1, one[method].to_numpy() < 1
        confirm = dry3 & (~wet_before | dry1)
        equally = plan_n_driest(part[method], int(confirm.sum()))
        plans = {
            "commit at lead 3": (dry3, dry3),
            "confirm if unstable": (confirm, dry3 & ~wet_before),
            "always wait for lead 1": (dry1, np.zeros(len(part), bool)),
            "commit at lead 3, equally cautious": (equally, equally),
        }
        for name, (acc, early) in plans.items():
            row = dict(
                method=method,
                policy=name,
                **decision_scores(acc, y, 1.0),
                early_planned_percent=100 * early.sum() / max(acc.sum(), 1),
                reference="commit at lead3, equally cautious",
                comparison_metric="rain-affected accepted",
            )
            row.update(paired_interval(part.day, (acc & (y >= 1)).astype(float) - (equally & (y >= 1)), total=True))
            policies.append(row)
        for metric, difference in [
            ("rain-affected accepted", (confirm & (y >= 1)).astype(float) - (dry3 & (y >= 1))),
            ("usable excluded", (~confirm & (y < 1)).astype(float) - (~dry3 & (y < 1))),
        ]:
            policies.append(
                dict(
                    method=method,
                    policy="confirm if unstable",
                    reference="commit at lead3",
                    comparison_metric=metric,
                    **paired_interval(part.day, difference, total=True),
                )
            )
    dry3, dry1 = part.rain_lead3.to_numpy() < 1, part.rain_lead1.to_numpy() < 1
    candidates, n = np.flatnonzero(dry3), int((dry3 & wet_before).sum())

    def defer(score):
        result = np.zeros(len(part), bool)
        result[candidates[np.lexsort((np.random.default_rng(0).random(len(candidates)), -np.asarray(score)[candidates]))[:n]]] = (
            True
        )
        return result

    plans = {
        "revision history": dry3 & wet_before,
        "raw lead3": defer(part.rain_lead3),
        "regional lead3": defer(part.rain_lead3_region),
        "MLP lead3": defer(part.MLP),
        "classifier lead3": defer(part.logistic_ge1),
        "quantile lead3": defer(part.prob_ge1 + 1e-6 * part.qmean),
    }
    plans = {name: dry3 & (~d | dry1) for name, d in plans.items()}
    plans["nothing deferred"] = dry3
    plans["equally cautious without later look"] = plan_n_driest(part.rain_lead3, int(plans["revision history"].sum()))
    ref = plans["revision history"] & (y >= 1)
    for name, acc in plans.items():
        triggers.append(
            dict(
                trigger=name,
                deferred=n if name not in ("nothing deferred", "equally cautious without later look") else 0,
                **decision_scores(acc, y, 1.0),
                **paired_interval(part.day, (acc & (y >= 1)).astype(float) - ref, total=True),
            )
        )
    random = [
        decision_scores(
            dry3 & (~np.isin(np.arange(len(part)), np.random.default_rng(i).choice(candidates, n, replace=False)) | dry1), y, 1.0
        )
        for i in range(50)
    ]
    triggers.append(
        dict(
            trigger="random (mean of 50 draws)",
            deferred=n,
            **{name: float(np.mean([r[name] for r in random])) for name in random[0]},
        )
    )
    return policies, triggers


def robustness_jobs(config, reports, processed, selection):
    """Original six-loss and LR-schedule experiments; exact S06 jobs reused whenever identical."""
    existing = selected_jobs(config, reports, processed, selection, "oof")
    _, _, out, _ = paths_for(config)
    jobs = []
    losses = [
        ("Huber delta1", "huber", 1.0),
        ("Huber delta2", "huber", 2.0),
        ("Huber delta5", "huber", 5.0),
        ("Huber delta10", "huber", 10.0),
        ("squared error", "mse", 5.0),
        ("pinball median", "quantile", 5.0),
        ("ReduceLROnPlateau", "huber", 5.0),
    ]
    for protocol, identifier in selected_protocols(reports).items():
        for label, loss, delta in losses:
            for lead in config["screening_leads"]:
                for repeat in range(repeats(config)):
                    for fold in range(5):
                        architecture = dict(selection["architectures"][protocol]["MLP"], loss=loss)
                        seed = 100 * lead + 1000 * repeat + fold
                        candidates = [
                            j
                            for j in existing
                            if j["protocol"] == protocol
                            and j["family"] == "MLP"
                            and j["lead"] == lead
                            and j["fold"] == fold
                            and j["seed"] == seed
                            and j["architecture"] == architecture
                        ]
                        if candidates and delta == 5.0 and label != "ReduceLROnPlateau":
                            job = dict(candidates[0], kind="point")
                        else:
                            job = job_base(config, reports, processed, protocol, identifier, lead, fold)
                            job.update(
                                kind="schedule" if label == "ReduceLROnPlateau" else "point",
                                family="MLP",
                                method="robustness " + label,
                                repeat=repeat,
                                seed=seed,
                                phase="oof",
                                architecture=architecture,
                                training=dict(config["training"], huber_delta=delta),
                                exclude_extremes=selection["extreme_policy"][protocol]["exclude_extremes"],
                            )
                        job.update(section=label, output_reports=str(out))
                        jobs.append(job)
    return jobs


def robustness_stage(config, reports, processed, out, data_out):
    selection = json.loads((out / "point_selection.json").read_text())
    point = pd.concat([read_frame(data_out / f"point_{s}.csv.gz") for s in ("oof", "test")], ignore_index=True)
    point = point[point.repeat.eq(0)]
    frames, records = collect(robustness_jobs(config, reports, processed, selection), config, out)
    fitted = pd.concat(frames, ignore_index=True)
    write_csv(fitted, data_out / "robustness_oof.csv.gz")
    write_csv(pd.DataFrame(records), out / "robustness_fit_log.csv")
    sweep = []
    for key, part in fitted.groupby(["protocol", "analysis", "lead", "repeat"]):
        y, p, raw = part.observed.to_numpy(), part.predicted.to_numpy(), part.raw.to_numpy()
        score = amount_scores(y, p)
        raw_score = amount_scores(y, raw)
        score.update(
            protocol=key[0],
            analysis=key[1],
            lead=key[2],
            repeat=key[3],
            criterion=0.5 * (score["MAE"] / raw_score["MAE"] + score["RMSE"] / raw_score["RMSE"])
            if raw_score["MAE"] and raw_score["RMSE"]
            else np.nan,
            rainfall_ratio=float(p.sum() / y.sum()) if y.sum() else np.nan,
            dry_MAE=float(np.abs(y - p)[y < 1].mean()) if (y < 1).any() else np.nan,
            wet_MAE=float(np.abs(y - p)[y >= 1].mean()) if (y >= 1).any() else np.nan,
        )
        sweep.append(score)
    write_csv(pd.DataFrame(sweep), out / "robustness_loss_sweep.csv")
    scheduled = fitted[fitted.analysis.eq("ReduceLROnPlateau")]
    fixed = fitted[fitted.analysis.eq("Huber delta5")]
    pairs = scheduled.merge(fixed, on=["protocol", "lead", "repeat", "sample_id"], suffixes=("", "_fixed"), validate="one_to_one")
    schedule_rows = []
    for key, part in pairs.groupby(["protocol", "lead", "repeat"]):
        schedule_rows.append(
            dict(
                protocol=key[0],
                lead=key[1],
                repeat=key[2],
                **paired_interval(
                    part.day, np.abs(part.observed - part.predicted) - np.abs(part.observed - part.predicted_fixed)
                ),
            )
        )
    write_csv(pd.DataFrame(schedule_rows), out / "robustness_schedule.csv")
    diagnostics = robustness_descriptive(config, reports, processed, out, point)
    qc = quality_flag_diagnostic(config, reports, processed, out, selection)
    write_csv(qc, out / "robustness_quality_flags.csv")
    scope = [
        dict(
            section="reference rows / dry wet / lookup comparison", state="regenerated", reason="saved S06 predictions, same rows"
        ),
        dict(
            section="quality flags", state="regenerated", reason="frozen clean training; saved MLP weights, raw complete targets"
        ),
        dict(section="loss sweep", state="regenerated", reason="six original losses; validation only; internal stopping"),
        dict(
            section="selection bias",
            state="not applicable",
            reason="the historical scored-fold stopping regime is forbidden "
            "by the revised contract; all revised fits already use inner stopping. Original notebook10 section4 remains "
            "historical; no invalid duplicate fits are launched. Guard/mask audit is regenerated.",
        ),
        dict(section="accuracy and cost", state="reused actual measurements", reason="S06 per-fit timing and parameter evidence"),
        dict(
            section="learning curves",
            state="reused actual histories",
            reason="all existing fold histories; no duplicate neural fits",
        ),
        dict(section="SEEPS", state="regenerated", reason="fold-training climate for OOF; full development climate for test"),
        dict(section="season and station mix", state="regenerated", reason="descriptive after freeze; no settings changed"),
        dict(
            section="ReduceLROnPlateau",
            state="regenerated",
            reason="original callback on inner stopping; paired fixed-rate reference",
        ),
        dict(
            section="temperature notebook09 and appendix",
            state="historical",
            reason="outside revised rain-only scope; never executed",
        ),
    ]
    write_csv(pd.DataFrame(scope), out / "robustness_scope.csv")
    return [
        "robustness_fit_log.csv",
        "robustness_loss_sweep.csv",
        "robustness_schedule.csv",
        "robustness_quality_flags.csv",
        "robustness_scope.csv",
    ] + diagnostics, ["robustness_oof.csv.gz"]


def robustness_descriptive(config, reports, processed, out, point):
    rows, comparisons, mix, costs, curves, guards, seeps_values, drywet = [], [], [], [], [], [], [], []
    for (protocol, partition, lead, fold), part in point.groupby(["protocol", "partition", "lead", "fold"]):
        # Statistical and neural test rows use the same -1 fold; OOF references use the exact frozen fold.
        job = job_base(config, reports, processed, protocol, selected_protocols(reports)[protocol], int(lead), int(fold))
        data, masks = fold_data(job, partition == "test")
        train = data.loc[masks["train"]]
        climate = seeps_climate(train.station_code, season(train.day), train.obs_mm)
        for method, p in part.groupby("method"):
            c = climate.reindex(pd.MultiIndex.from_arrays([p.station_code.to_numpy(), season(p.day)]))
            values = seeps(p.observed, p.predicted, c.p1, c.t2)
            scored = p[["protocol", "partition", "sample_id", "day", "lead", "method", "observed", "predicted"]].copy()
            scored["SEEPS"] = values
            seeps_values.append(scored)
            row = dict(
                protocol=protocol,
                partition=partition,
                lead=lead,
                fold=fold,
                method=method,
                **amount_scores(p.observed, p.predicted),
                rainfall_ratio=float(p.predicted.sum() / p.observed.sum()) if p.observed.sum() else np.nan,
                SEEPS=float(np.nanmean(values)) if np.isfinite(values).any() else np.nan,
                seeps_rows=int(np.isfinite(values).sum()),
                forecast_dry_percent=float(100 * p.predicted.le(0.2).mean()),
                observed_dry_percent=float(100 * p.observed.le(0.2).mean()),
                reason="" if np.isfinite(values).any() else "no valid training climate: wet support or p1 outside [0.10,0.85]",
            )
            rows.append(row)
        pivot = part.pivot(index="sample_id", columns="method", values="predicted")
        base = part.drop_duplicates("sample_id").set_index("sample_id").loc[pivot.index]
        for right in ("lookup_median", "A0 raw forecast", "A2 linear regression on the residual"):
            if right in pivot and "MLP" in pivot:
                comparisons.append(
                    dict(
                        protocol=protocol,
                        partition=partition,
                        lead=lead,
                        fold=fold,
                        right=right,
                        **paired_interval(base.day, np.abs(base.observed - pivot.MLP) - np.abs(base.observed - pivot[right])),
                    )
                )
        if lead in config["screening_leads"]:
            shares = pd.Series(season(train.day)).value_counts(normalize=True)
            for method in POINT:
                p = part[part.method.eq(method)]
                if not len(p):
                    continue
                err = np.abs(p.observed - p.predicted)
                seasons = season(p.day)
                seasonal = {
                    s: float(err[np.asarray(seasons) == s].mean()) if (np.asarray(seasons) == s).any() else np.nan
                    for s in ("DJF", "MAM", "JJA", "SON")
                }
                needed = shares[shares.gt(0)].index
                reweighted = (
                    sum(shares[s] * seasonal[s] for s in needed) if all(np.isfinite(seasonal[s]) for s in needed) else np.nan
                )
                mix.append(
                    dict(
                        protocol=protocol,
                        partition=partition,
                        lead=lead,
                        fold=fold,
                        method=method,
                        rows=len(p),
                        stations=int(p.station_code.nunique()),
                        wet_share=float(p.observed.ge(1).mean()),
                        telemetry_share=float(p.telemetry.mean()),
                        MAE=float(err.mean()),
                        reweighted_MAE=reweighted,
                        **{f"MAE_{k}": v for k, v in seasonal.items()},
                        MAE_telemetry=float(err[p.telemetry.eq(1)].mean()) if p.telemetry.eq(1).any() else np.nan,
                        MAE_other=float(err[p.telemetry.eq(0)].mean()) if p.telemetry.eq(0).any() else np.nan,
                    )
                )
        if lead == 1 and partition == "validation":
            x = static_inputs(data, 1, include_temperature=False, strict_missing=True)
            start = time.perf_counter()
            linear_residual(x, data.obs_mm - data.rain_lead1, masks["train"])
            costs.append(
                dict(
                    protocol=protocol,
                    method="A2 linear regression on the residual",
                    lead=1,
                    fold=fold,
                    repeat=0,
                    trainable_parameters=x.shape[1] + 1,
                    refit_seconds=time.perf_counter() - start,
                    probe_seconds=0.0,
                    inference_seconds=np.nan,
                    score_rows=int(masks["score"].sum()),
                    reason="least-squares timing includes prediction of all fold rows; no separate inference timing",
                )
            )
    pooled_seeps, seeps_comparisons = [], []
    for key, part in pd.concat(seeps_values, ignore_index=True).groupby(["protocol", "partition", "lead"]):
        for method, p in part.groupby("method"):
            ok = p.SEEPS.notna()
            pooled_seeps.append(
                dict(
                    protocol=key[0],
                    partition=key[1],
                    lead=key[2],
                    method=method,
                    rows=len(p),
                    seeps_rows=int(ok.sum()),
                    SEEPS=float(p.loc[ok, "SEEPS"].mean()) if ok.any() else np.nan,
                    forecast_dry_percent=float(100 * p.loc[ok, "predicted"].le(0.2).mean()) if ok.any() else np.nan,
                    observed_dry_percent=float(100 * p.loc[ok, "observed"].le(0.2).mean()) if ok.any() else np.nan,
                    reason="" if ok.any() else "no valid fold-training climate",
                )
            )
        pivot = part.pivot(index="sample_id", columns="method", values="SEEPS")
        base = part.drop_duplicates("sample_id").set_index("sample_id").loc[pivot.index]
        for method in ("MLP", "MLP + keep zero", "A4 + keep zero"):
            if method in pivot:
                seeps_comparisons.append(
                    dict(
                        protocol=key[0],
                        partition=key[1],
                        lead=key[2],
                        method=method,
                        **paired_interval(base.day, pivot[method] - pivot["A0 raw forecast"]),
                    )
                )
    for key, part in point.groupby(["protocol", "partition", "lead"]):
        pivot = part.pivot(index="sample_id", columns="method", values="predicted")
        base = part.drop_duplicates("sample_id").set_index("sample_id").loc[pivot.index]
        dry = base.observed.lt(1).to_numpy()
        for method in pivot:
            error = np.abs(base.observed.to_numpy() - pivot[method].to_numpy())
            drywet.append(
                dict(
                    protocol=key[0],
                    partition=key[1],
                    lead=key[2],
                    method=method,
                    dry_rows=int(dry.sum()),
                    wet_rows=int((~dry).sum()),
                    dry_MAE=float(error[dry].mean()) if dry.any() else np.nan,
                    wet_MAE=float(error[~dry].mean()) if (~dry).any() else np.nan,
                    reason="" if dry.any() and (~dry).any() else "absent dry or wet stratum",
                )
            )
        gain = np.abs(base.observed - pivot["A2 linear regression on the residual"]) - np.abs(base.observed - pivot.MLP)
        drywet.append(
            dict(
                protocol=key[0],
                partition=key[1],
                lead=key[2],
                method="share of MLP gain over A2 from dry days",
                gain_dry_percent=float(100 * gain[dry].sum() / gain.sum()) if gain.sum() else np.nan,
                reason="" if gain.sum() else "zero total MLP gain",
            )
        )
        for right in ("lookup_median", "A0 raw forecast", "A2 linear regression on the residual"):
            if right in pivot:
                comparisons.append(
                    dict(
                        protocol=key[0],
                        partition=key[1],
                        lead=key[2],
                        fold=-2,
                        right=right,
                        **paired_interval(base.day, np.abs(base.observed - pivot.MLP) - np.abs(base.observed - pivot[right])),
                    )
                )
    fits = pd.read_csv(out / "point_fit_log.csv")
    for record in fits[fits.phase.eq("oof")].to_dict("records"):
        meta = json.loads((reports / "fit_cache" / f"{record['cache_id']}.json").read_text())
        costs.append(
            {
                k: record[k]
                for k in (
                    "protocol",
                    "method",
                    "lead",
                    "fold",
                    "repeat",
                    "trainable_parameters",
                    "probe_seconds",
                    "refit_seconds",
                    "inference_seconds",
                    "score_rows",
                    "best_epoch",
                )
            }
        )
        data, masks = fold_data(dict(meta["context"], reports=str(reports), processed=str(processed)))
        guards.append(
            dict(
                protocol=record["protocol"],
                lead=record["lead"],
                method=record["method"],
                fold=record["fold"],
                inner_fit_rows=int(masks["inner_fit"].sum()),
                internal_stopping_rows=int(masks["inner_stop"].sum()),
                scored_overlap=int(((masks["inner_fit"] | masks["inner_stop"]) & masks["score"]).sum()),
            )
        )
        if record["method"].startswith("MLP_") and record["lead"] in (1, 7) and record["repeat"] == 0:
            architecture = meta["context"]["architecture"]
            residual = (data.obs_mm - data[f"rain_lead{record['lead']}"]).to_numpy()

            def loss(mask):
                error = np.abs(residual[mask])
                delta = config["training"]["huber_delta"]
                return float(
                    np.mean(
                        error**2
                        if architecture["loss"] == "mse"
                        else np.where(error <= delta, 0.5 * error**2, delta * (error - 0.5 * delta))
                    )
                )

            for epoch, (tr, va) in enumerate(zip(meta["fit"]["history"]["loss"], meta["fit"]["history"]["val_loss"]), 1):
                a, b = loss(masks["inner_fit"]), loss(masks["inner_stop"])
                curves.append(
                    dict(
                        protocol=record["protocol"],
                        method=record["method"],
                        lead=record["lead"],
                        fold=record["fold"],
                        epoch=epoch,
                        best_epoch=record["best_epoch"],
                        training_relative_loss=tr / a if a else np.nan,
                        stopping_relative_loss=va / b if b else np.nan,
                    )
                )
    outputs = [
        ("robustness_reference_scores", rows),
        ("robustness_comparisons", comparisons),
        ("robustness_mix", mix),
        ("robustness_cost", costs),
        ("robustness_curves", curves),
        ("robustness_stopping_audit", guards),
        ("robustness_seeps", pooled_seeps),
        ("robustness_seeps_comparisons", seeps_comparisons),
        ("robustness_dry_wet", drywet),
    ]
    for name, result in outputs:
        write_csv(pd.DataFrame(result), out / f"{name}.csv")
    # Original dry/wet and station/season breakdowns were already computed on these exact S06 predictions.
    return [name + ".csv" for name, _ in outputs]


def quality_flag_diagnostic(config, reports, processed, out, selection):
    """Score extra QC-excluded days using saved full-development weights, never refit on unchecked labels."""
    audit = read_frame(processed / "rain_daily_audit.csv.gz")
    raw = read_frame(processed / "daily_obs_qc.csv.gz")
    audit = audit.merge(
        raw[["station_code", "day", "raw_obs_mm", "raw_hours"]], on=["station_code", "day"], how="left", validate="one_to_one"
    )
    fits = pd.read_csv(out / "point_fit_log.csv")
    full, splits = screen_inputs(str(processed), str(reports))
    result = []
    for protocol, identifier in selected_protocols(reports).items():
        test_days = splits.loc[splits.config_id.eq(identifier) & splits.outer_role.eq("test"), "day"].unique()
        clean_ids = set(full.loc[full.day.isin(test_days), "sample_id"])
        extra = audit[audit.day.isin(test_days) & audit.raw_hours.eq(24) & audit.raw_obs_mm.notna()].copy()
        extra["obs_mm"] = extra.raw_obs_mm
        finite = np.logical_and.reduce(
            [
                np.isfinite(model_inputs(extra, k, include_temperature=False, strict_missing=True)).all(axis=1)
                for k in config["leads"]
            ]
        )
        extra = extra[finite].reset_index(drop=True)
        # Raw invalid/sentinel values remain invalid; they cannot become valid by disabling quality flags.
        extra = extra[extra.invalid_hours.eq(0)].reset_index(drop=True)
        for lead in config["leads"]:
            job = job_base(config, reports, processed, protocol, identifier, lead, -1)
            train_data, masks = fold_data(job, True)
            train = train_data[masks["train"]]
            combined = pd.concat([train, extra], ignore_index=True)
            fit_mask = np.arange(len(combined)) < len(train)
            baselines = amount_baselines(combined, lead, fit_mask, include_temperature=False, strict_missing=True)
            mlp_method = "MLP_" + selection["architectures"][protocol]["MLP"]["loss"]
            records = fits[
                fits.protocol.eq(protocol)
                & fits.phase.eq("final")
                & fits.method.eq(mlp_method)
                & fits.lead.eq(lead)
                & fits.repeat.eq(0)
            ]
            if len(records) != s06_controls(config)["final_members"]:
                raise RuntimeError("Missing saved MLP final members for quality-flag diagnostic")
            prediction = []
            if len(extra):
                import keras

                x = point_arrays(train, "MLP", lead)
                xe = point_arrays(extra, "MLP", lead)
                for record in records.to_dict("records"):
                    keras.backend.clear_session()
                    model = build_point(x, "MLP", selection["architectures"][protocol]["MLP"], config["training"])
                    weights = reports / "fit_cache" / f"{record['cache_id']}.weights.h5"
                    meta = json.loads(weights.with_name(f"{record['cache_id']}.json").read_text())
                    if sha256(weights) != meta["weights_sha256"]:
                        raise RuntimeError("Changed saved MLP weights")
                    model.load_weights(weights)
                    prediction.append(nets.predict(model, xe))
                    del model
                keras.backend.clear_session()
            methods = {
                "A0 raw forecast": extra[f"rain_lead{lead}"].to_numpy(),
                "A2 linear regression on the residual": baselines["A2 linear regression on the residual"][len(train) :],
                "MLP": np.maximum(0, extra[f"rain_lead{lead}"].to_numpy() + np.mean(prediction, axis=0))
                if prediction
                else np.array([]),
            }
            flagged = ~extra.sample_id.isin(clean_ids).to_numpy()
            for name, mask in [("with flags", ~flagged), ("without flags", np.ones(len(extra), bool)), ("flagged only", flagged)]:
                for method, pred in methods.items():
                    row = dict(
                        protocol=protocol,
                        lead=lead,
                        population=name,
                        method=method,
                        rows=int(mask.sum()),
                        **(
                            amount_scores(extra.obs_mm.to_numpy()[mask], pred[mask])
                            if mask.any()
                            else dict(MAE=np.nan, RMSE=np.nan)
                        ),
                        reason="" if mask.any() else "no complete eligible days",
                    )
                    result.append(row)
    return pd.DataFrame(result)


def stage_marker(config):
    return "S07_proof_of_concept.json" if s06_controls(config)["profile"] == "proof_of_concept" else "S07_verified.json"


def checked_artifacts(marker):
    saved = json.loads(marker.read_text(encoding="utf-8"))
    for path, digest_ in saved["artifacts"].items():
        if not (ROOT / path).is_file() or sha256(ROOT / path) != digest_:
            raise RuntimeError(f"Changed S07 artifact: {path}; preserve and inspect")
    return saved


def run_verified(config):
    reports, processed, out, data_out = paths_for(config)
    acceptance = out / "S06_ACCEPTANCE.json"
    if not acceptance.exists():
        raise RuntimeError("S07 requires independent S06 acceptance in the same execution profile")
    accepted = json.loads(acceptance.read_text())
    expected_status = "accepted_provisional" if s06_controls(config)["profile"] == "proof_of_concept" else "accepted"
    if accepted["status"] != expected_status or accepted["computational_checkpoint_sha256"] != sha256(out / s06_marker(config)):
        raise RuntimeError("S06 acceptance does not match the computational checkpoint/profile")
    dependencies = {
        name: sha256(ROOT / f"src/dlnn/{name}.py")
        for name in ("evaluation", "training", "experiments", "nets", "rain", "validation", "bootstrap", "features")
    }
    identity = dict(
        config=config,
        sources=dependencies,
        s06=sha256(out / s06_marker(config)),
        acceptance=sha256(acceptance),
        data=common_identity(reports, processed),
    )
    fingerprint = digest(identity)
    marker = out / stage_marker(config)
    if marker.exists():
        saved = checked_artifacts(marker)
        if saved["fingerprint"] != fingerprint:
            raise RuntimeError("S07 checkpoint configuration/source changed; preserve and inspect")
        print("S07: reused verified compatible artifacts", flush=True)
        return
    all_artifacts = {}
    previous = fingerprint
    for name, execute in [
        ("11_probabilistic", probabilistic_stage),
        ("08_agriculture", agriculture_stage),
        ("10_robustness", robustness_stage),
    ]:
        submarker = out / f"S07_{name}.json"
        subidentity = digest(dict(fingerprint=fingerprint, previous=previous, step=name))
        if submarker.exists():
            result = checked_artifacts(submarker)
            if result["fingerprint"] != subidentity:
                raise RuntimeError(f"Incompatible S07 substep: {name}")
            print(f"S07 {name}: reused verified compatible artifacts", flush=True)
        else:
            print(f"S07 {name}: starting {stamp()}", flush=True)
            names, data_names = execute(config, reports, processed, out, data_out)
            paths = [out / n for n in names] + [data_out / n for n in data_names]
            for filename in ("quantile_fit_log.csv", "robustness_fit_log.csv"):
                if filename in names:
                    fits = pd.read_csv(out / filename)
                    for key in fits.cache_id.unique():
                        cache = reports / (
                            "s07_fit_cache" if (reports / "s07_fit_cache" / f"{key}.json").exists() else "fit_cache"
                        )
                        paths.extend(cache / f"{key}{suffix}" for suffix in (".json", ".npz"))
            result = dict(
                fingerprint=subidentity,
                finished_utc=stamp(),
                artifacts={p.relative_to(ROOT).as_posix(): sha256(p) for p in paths},
            )
            atomic_json(submarker, result)
        all_artifacts.update(result["artifacts"])
        all_artifacts[submarker.relative_to(ROOT).as_posix()] = sha256(submarker)
        previous = sha256(submarker)
    atomic_json(
        marker,
        dict(
            slice="S07",
            fingerprint=fingerprint,
            finished_utc=stamp(),
            profile=s06_controls(config)["profile"],
            full_scientific_budget_completed=s06_controls(config)["profile"] == "full",
            agent_acceptance_pending=True,
            artifacts=all_artifacts,
            limitations=[
                "retrospective archive decisions; historical and provisional holdout exposure",
                "dressed OOF uses outer-training internal stopping predictions; epoch-selection optimism",
                "historical leaky-stopping comparison not applicable to revised safeguards",
            ],
        ),
    )


def fit_plan(config):
    """Inventory only: no fitting, inference, production output or computation-marker mutations."""
    reports, processed, out, _ = paths_for(config)
    selection = json.loads((out / "point_selection.json").read_text())
    quantile = quantile_jobs(config, reports, processed, selection)
    final_count = (
        len(selected_protocols(reports)) * len(config["leads"]) * repeats(config) * s06_controls(config)["final_members"]
    )
    robust = robustness_jobs(config, reports, processed, selection)
    # Exact pre-existing S06 job matches reuse the unchanged point cache; new S07 jobs are not run here.
    existing_ids = set(pd.read_csv(out / "point_fit_log.csv").cache_id)
    existing_contexts = [json.loads((reports / "fit_cache" / f"{key}.json").read_text())["context"] for key in existing_ids]
    reusable = 0
    for job in robust:
        actual = {k: v for k, v in job.items() if k not in ("kind", "section", "output_reports", "reports", "processed")}
        if job["kind"] == "point" and any(all(context.get(k) == v for k, v in actual.items()) for context in existing_contexts):
            reusable += 1
    new_robust = len(robust) - reusable
    s05 = pd.read_csv(reports / "screen_fit_log.csv")
    seconds = float(s05.wall_seconds.median())
    return dict(
        profile=s06_controls(config)["profile"],
        quantile_oof_jobs=len(quantile),
        quantile_final_jobs=final_count,
        robustness_jobs=len(robust),
        compatible_s06_robustness_jobs=reusable,
        new_jobs=len(quantile) + final_count + new_robust,
        new_model_fit_calls=2 * (len(quantile) + new_robust) + final_count,
        quantile_repeats=repeats(config),
        robustness_repeats=repeats(config),
        workers=config["compute"]["workers"],
        s05_median_probe_refit_seconds=seconds,
        rough_hours_at_observed_s05_rate=(len(quantile) + new_robust + final_count / 2)
        * seconds
        / config["compute"]["workers"]
        / 3600,
        estimate_limit="S05 point timing is only a scale reference; quantile/schedule fits and diagnostics may take longer",
        scope="all original quantile/reference/agricultural analyses and nine robustness sections; historical "
        "scored-fold stopping comparison explicitly not applicable; no temperature rerun",
        numerical_execution_started=False,
    )
