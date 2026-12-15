# Final revision: preflight audit

Audit date: 15 December 2026. This is an environment and source inspection record for S00, not evidence that revised experiments have completed. Resources below are a live snapshot and can change while other applications run. All project paths in this record are relative to the repository root.

## Available local environment

| Item | Observed state |
|---|---|
| Registered standalone interpreter | Python 3.12.2, 64-bit Windows; available through `py -3.12` |
| Existing Anaconda interpreter | Python 3.13.9, 64-bit Windows; installed outside this repository |
| Repository environment at inspection | No `.venv` existed |
| Default `python` command | WindowsApps alias; do not assume it selects the intended interpreter |
| CPU | Intel Core i7-1255U; 10 cores, 12 logical processors |
| RAM | Approximately 23.7 GiB total; 3.4 GiB free at inspection |
| Graphics | Intel Iris Xe; no NVIDIA command-line utility found |
| Free workspace-drive storage | Approximately 108 GiB |
| Git tools | Git and GitHub CLI available |

Installed-package metadata was inspected without modifying either existing interpreter:

| Package | Standalone Python 3.12.2 | Anaconda Python 3.13.9 |
|---|---:|---:|
| numpy | 1.26.4 | 2.3.5 |
| pandas | 2.2.0 | 2.3.3 |
| matplotlib | 3.11.2 | 3.10.9 |
| ipykernel | 7.4.0 | 6.31.0 |
| nbconvert | 7.17.2 | 7.16.6 |
| TensorFlow / Keras | Not installed | Not installed |
| pytest / ruff | Not installed | Not installed |

The existing Jupyter `python3` kernelspec invokes the literal `python` command. An explicitly selected isolated environment/kernel is necessary before notebook execution. Package metadata is not an import or fit test; the run manifest must record the environment actually used and S00 must separately verify TensorFlow imports, a neural fit, tests and lint.

`pyproject.toml` declares Python >=3.9, pandas >=2.2 and optional notebook, deep-learning and development dependencies. The historical `requirements-lock.txt` pins TensorFlow 2.22.0, Keras 3.16.0, numpy 2.5.5 and pandas 3.1.2, and includes platform-specific packages such as `appnope`. Its compatibility with the chosen Windows interpreter must be checked rather than assumed. Existing global environments should remain unchanged; an isolated compatible installation is the minimal reproducible option if no usable project environment is found.

The hardware supports local CPU execution. Free RAM is limited relative to total RAM, so avoid unnecessary full copies of the complete forecast table and unrestricted parallel neural fits. The availability of a working TensorFlow CPU installation and successful fit remains a separate acceptance requirement.

## Local input availability

| Existing input | Compressed bytes |
|---|---:|
| `data/interim/snirh_hourly.csv.gz` | 4,482,833 |
| `data/interim/ecmwf_ifs025_all_stations.csv.gz` | 36,208,509 |
| `data/processed/rain_daily_model.csv.gz` | 6,758,414 |

The `data/` tree contained approximately 1.67 GB in decimal units: 232 raw files (87.4 MB), 749 Open-Meteo files (1.28 GB), 99 interim files (276 MB), 11 processed files (30.0 MB) and the existing external weather-event file. These are storage counts, not precipitation-coverage results. Historical prediction, tuning, probabilistic, agriculture and robustness outputs are present. No network extraction was started for this audit. Completeness, quality, selected station/cell counts and eligibility must be recomputed by the approved slices.

The interim SNIRH schema retains station, UTC timestamp, precipitation/temperature values and their source flags. The ECMWF schema includes leads 0-7, temperature and explicit lead-5/7 precipitation fill flags. Revised modelling must inspect those flags instead of treating historical filled values as original forecasts.

## Original model configurations and seed contract

The selected historical settings below were recomputed from the mean `criterion` over leads 1, 3 and 7 in the existing tuning CSVs. That historical criterion averages relative MAE and relative RMSE. These are starting settings for screening, not revised selections.

| Family | Verified historical setting | Evidence |
|---|---|---|
| MLP | Huber loss; 32 units; 2 hidden layers; dropout 0.2 | `reports/rain_mlp_tuning.csv`, 108 rows / 36 configurations |
| SimpleRNN | 16 recurrent units; dense layer 32; dropout 0.0; Huber loss | `reports/rain_rnn_tuning.csv`, 36 rows / 12 configurations; `src/dlnn/nets.py` |
| Quantile MLP | Selected MLP hidden architecture; 19 noncrossing quantiles, 0.05-0.95; pinball loss | `notebooks/11_quantile_mlp.ipynb`, `src/dlnn/nets.py` |

Original shared training defaults in `nets.py` are Adam, learning rate 0.001, L2 0.0001, maximum 300 epochs, early-stopping patience 15, batch size 512 and Huber delta 5 mm. These defaults must be recorded as effective values in the revised manifest, together with any approved changes.

- Tuning: seed base 0, with fold seed `base + fold_index`.
- Original final point-model runs: seed base `100 * lead`, then add the fold index; test predictions average five fold models.
- Original MLP/RNN seed diagnostics: leads 1/3/7, repeat index 0-4, base `100 * lead + 1000 * repeat`; repeat 0 reuses the main run.
- Original quantile MLP: all leads 1-7, repeat index 0-2, base `100 * lead + 1000 * repeat`, then add the fold index; three repeats and five folds.
- `set_seed` sets Keras/Python/NumPy seeds through `keras.utils.set_random_seed` and enables TensorFlow deterministic operations.

Original point-model notebooks used the scored fold for early stopping. The approved revised protocols require a separate inner stopping subset; retaining historical settings does not authorize retaining that leakage. C original remains historical evidence.

## Workload and timing evidence

The following are nominal fold-fit counts before infeasibility decisions, compatible cache reuse, additional references and robustness. They are workload arithmetic, not completed-run counts or local runtime measurements.

| Component | Nominal neural fold fits |
|---|---:|
| A screening: 16 candidates x 5 folds x 2 architectures x 3 leads | 480 |
| B/C screening: 2 protocols x 5 folds x 2 architectures x 3 leads | 60 |
| Selected A/B/C tuning: 3 x (36 MLP + 12 RNN) x 3 leads x 5 folds | 2,160 |
| Selected seven-lead main MLP/RNN fits: 3 x 2 x 7 x 5 | 210 |
| Additional representative point-model repeats: 3 x 2 x 3 x 4 x 5 | 360 |
| Quantile MLP: 3 protocols x 7 leads x 3 repeats x 5 folds | 315 |

Extreme-training comparisons, original neural references, detail comparisons and existing robustness add work. Optional refitting after inner epoch selection also increases counts. Do not treat this table as an exhaustive total or silently reduce required experiments to fit it.

The existing `reports/robustness.csv`, section `accuracy and cost, lead 1`, records historical mean training times of 1.8054 seconds/fold for MLP (19 median best epochs), 2.3588 seconds/fold for SimpleRNN (18 epochs) and 5.3614 seconds/fold for the linear Huber network (112 epochs). The saved notebook output identifies an **arm64 CPU with Python 3.13.15**, a different system from the local Windows host. Historical README estimates are about 20 minutes for the original MLP search, 10 minutes for the RNN search, 10 minutes for quantiles and 15 minutes for robustness. None is a validated estimate for this revision. A timed local smoke fit and actual eligible-row counts must establish the local estimate.

## Dataset access and acceptance limits

Root-agent GitHub preflight verified repository access with **WRITE** permission and repository visibility **PRIVATE**. Write access permits the authorized dedicated-branch delivery; it does not establish evaluator access or authorize public data redistribution. The existing README still marks the report dataset link TODO. Keep visibility unchanged and record the pinned branch/commit and exact handover paths. The team must provide an approved evaluator-accessible link or confirm evaluator access before academic submission.

This document records no revised training results, test pass, lint pass, executed notebook, selected station count or completed experiment. Those claims require the corresponding execution logs, manifests and verified slice gates.
