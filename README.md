# AgroRain: can deep learning correct rainfall forecasts in the Alentejo?

## Final academic model

Open [AgroRain_B.ipynb](final_submission/AgroRain_B.ipynb) for the final temperature-and-wind agricultural backtest and [execution instructions](final_submission/README.md). Protocol B uses expanding-window validation and is the protocol for future model updates. The [A/B/C development comparison](final_submission/AgroRain.ipynb) retains the evidence behind that choice.

The [agricultural backtesting context](docs/PROJECT_CONTEXT.md#daily-rainfall-categories-for-agricultural-backtesting) records the five proposed daily rainfall categories for the next review. The archived backtests retain the thresholds used to produce their results.

## Previous rain-only revision

The December 2026 revision compares the original rainfall baselines, MLP and SimpleRNN on **nine selected SNIRH stations / eight ECMWF cells**, with leads 1–7 and the full 3 February 2024–29 September 2026 UTC calendar. There are 8,339 common eligible station-days on 957 dates. The revised features exclude temperature, observed rainfall lags and historical cross-lead forecast fills. Original data, notebooks, temperature investigation and results remain preserved.

**S06 and S07 provisional results are independently accepted. Full scientific acceptance remains pending; full grids and seed/member budgets are deferred. No further training is required to review this work.** The report author's starting point is the [technical handover](reports/revised/20261215_final/TECHNICAL_HANDOVER.md), with actual results, all 16 A screening candidates, uncertainty, limitations and submission dependencies.

### Review and verify saved results

From the repository root in PowerShell, use the existing environment:

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_final.py --config .\configs\agro_rain_final.json --verify-only
```

This command requires all accepted S01–S07 checkpoints, checks input hashes, environment, scientific fingerprints/caches and executed notebook hashes, and refuses missing or incompatible work. It performs no training, model inference, notebook execution, extraction or output rewriting. It does not create an environment or install dependencies. Use this command for verification; the ordinary runner can compute missing stages.

Checkpoint hashes include file bytes and line endings. The delivery's `.gitattributes` preserves recorded inputs, scientific source, configurations, revised artifacts and notebooks byte for byte during Git add/checkout. Keep those rules when copying/cloning this revision; editor-wide line-ending conversion would invalidate verification even when CSV values or Python logic look identical. Earlier commits predate this byte-preserving delivery correction.

Optional saved-score export, with the same verification first:

```powershell
& .\.venv\Scripts\python.exe .\scripts\export_handover.py --config .\configs\agro_rain_final.json
```

This refreshes the compact CSVs and PNG/SVG under `reports/revised/20261215_final/handover/` without fitting models. [Point scores](reports/revised/20261215_final/handover/point_scores.csv) retain all seven leads, validation/test, category counts, NaNs and reasons; [probability scores](reports/revised/20261215_final/handover/probabilistic_scores.csv) retain CRPS, interval coverage and Brier skill.

| Current artifact | Location |
|---|---|
| Frozen provisional / deferred full configurations | `configs/agro_rain_final.json` / `configs/agro_rain_full.json` |
| QC, imputation, forecasts, splits, screening and manifest | `reports/revised/20261215_final/` |
| Accepted point, probability, agriculture and robustness evidence | `reports/revised/20261215_final/proof_of_concept/` |
| Revised model table and keyed predictions | `data/processed/revised/20261215_final/` and its `proof_of_concept/` subfolder |
| Executed revised notebooks | `notebooks/revised/20261215_final/` |
| Check results and Git delivery | `reports/revised/20261215_final/S08_VERIFICATION.json`, `S09_DELIVERY.json` |

Scientific dependency order is QC/coverage → imputation/selection → aligned rain features → frozen A/B/C splits → 16-candidate screening → point models (05/06/07) → probability (11) → agriculture (08) → robustness (10). The accepted revised notebooks are already executed; open them with the `agro-rain-final` kernel to inspect their outputs. Their S06/S07 cells consume verified saved artifacts. Historical root notebooks have separate inputs and may train models. The [historical acquisition context](docs/PROJECT_CONTEXT.md#historical-open-meteo-acquisition-decisions) and extraction manuals describe data collection; the modelling specification and latest user scope are tracked in the [plan](AgroRain_Master_Implementation_Plan.md), [amendment](AgroRain_Orchestration_Amendment.md) and [status](IMPLEMENTATION_STATUS.md).

The recorded revised environment is Python 3.12.2, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.5 and pandas 3.1.2. Exact installed packages are in [requirements-resolved.txt](reports/revised/20261215_final/requirements-resolved.txt) and [environment.json](reports/revised/20261215_final/environment.json). Reuse `.venv`; the historical lock below describes a different Python/platform snapshot. A fresh Windows checkout can create a Python-3.12 environment, install that resolved requirements file, install this package with `python -m pip install -e . --no-deps`, and register the kernel with `python -m ipykernel install --sys-prefix --name agro-rain-final --display-name "AgroRain final"`. Do not replace an existing environment to inspect saved results.

For any explicitly requested future full computation, the standalone command is:

```powershell
& .\.venv\Scripts\python.exe -u .\scripts\run_final.py --config .\configs\agro_rain_full.json --through S07
```

**This is an expensive, user-run command; it has not been executed for this delivery.** It is not needed for the provisional scope. [Training contract](reports/revised/20261215_final/TRAINING_CONTRACT.md) and [execution guidance](reports/revised/20261215_final/S07_EXECUTION.md) record the original budgets and guards. Do not select later full-run settings using the provisional holdout results or remove caches to force a run.

### Interpretation and dataset access

The MLP reduces provisional test MAE, but gains are largely associated with dry-day correction; wet-day amounts, RMSE, category skill and total rainfall do not improve consistently. A's retrospective blocks and B's chronological windows answer different questions; compare methods on matched keys within a protocol. C revised controls the historical split with revised safeguards, while C original remains historical. Repeated historical/provisional test exposure, all-period station selection, rare extremes, gaps, limited geography and archived issuance semantics constrain claims. Agricultural backtests show retrospective decision-support associations, not proven operational benefit. See the handover for negative results and exact counts.

The repository is **private**. [Data pinned to byte-preserving delivery commit 6e63152](https://github.com/whatifjay/DLNN_2epoch/tree/6e63152d81f4649af8e392a5ad8e5214e270435a/data) are available to authorized repository users; evaluator access and redistribution rights still need team confirmation. No public dataset link or academic submission is claimed. The team must supply an approved evaluator-accessible link, confirm the group/deadline and course policies, finish the five-page report and assemble the actual group-named submission archive.

## Historical study and execution reference

**Everything below describes the preserved pre-revision study at baseline `751feed`; its station counts, metrics, environment and training instructions are historical. Use the current provisional guidance above for this delivery.**

Deep Learning Neural Networks project (NOVA IMS). Archived **ECMWF IFS 0.25°** forecasts (Open-Meteo Previous Runs, leads 0–7 days; the correction models cover leads 1–7) are compared with **SNIRH** rain-gauge observations at 95 Alentejo stations, 2024-01-01 → 2026-09-30 (UTC). All 95 are in training; the test year (Oct 2025 – Sep 2026) has data at 40 of them (23 grid cells, 58% of test days at telemetry stations). The project verifies the daily rainfall forecast, tests whether an **MLP** and a **SimpleRNN** (over the forecast's revision history) can correct its errors better than mean-bias correction and linear regression, and backtests dry-weather working-window decisions (< 1 mm/day, < 5 mm sensitivity). Temperature was explored but is outside the project scope (appendix).

## Historical dataset

- The historical dataset is preserved under `data/`; evaluator access must be resolved through the approved access process described above.
- Everything the notebooks need is committed under `data/`: raw downloads, interim files, the processed model table `data/processed/rain_daily_model.csv.gz`, and the model predictions.
- Sources: SNIRH rain-gauge observations (<https://snirh.apambiente.pt>), ECMWF IFS 0.25° forecasts from the Open-Meteo Previous Runs API (<https://open-meteo.com/en/docs/previous-runs-api>).

## Project layout

```
DLNN_2epoch/
├── pyproject.toml            package definition, dependencies, pytest and ruff settings
├── src/dlnn/                 importable package (`import dlnn`)
│   ├── paths.py              every file and folder location; import paths from here
│   ├── ecmwf.py              clean the downloaded ECMWF forecasts
│   ├── snirh.py              parse raw SNIRH exports; apply quality flags
│   ├── features.py           rain categories, dummy variables, ECMWF time helpers
│   ├── rain.py               daily rain model table, leak-safe inputs, baselines, amount/class scores
│   ├── validation.py         month-blocked folds with an 8-day gap
│   ├── bootstrap.py          intervals by resampling whole days (stations on one day share the weather)
│   ├── nets.py               Keras MLP, quantile MLP and SimpleRNN builders, early-stopping training (needs the dl extra)
│   └── temperature.py        hourly temperature table and metrics (appendix, outside the project scope)
├── scripts/                  command-line entry points
│   ├── download_snirh.py     download SNIRH station exports (network)
│   ├── parse_snirh.py        raw SNIRH → data/interim/snirh_hourly.csv.gz
│   ├── clean_ecmwf.py        Open-Meteo checkpoints → data/interim/ecmwf_ifs025*
│   ├── build_rain_table.py          → data/processed/rain_daily_model.csv.gz
│   ├── build_temperature_table.py   → data/processed/temperature_hourly.csv.gz (appendix)
│   └── snirh_header_counts.py
├── notebooks/                analysis, run in order
│   ├── 01_eda.ipynb
│   ├── 02_outliers.ipynb     writes data/processed/snirh_quality_flags.csv
│   ├── 03_forecast_vs_reality.ipynb   writes data/processed/rain_*_features.csv.gz
│   ├── 04_rain_verification.ipynb      error by lead, season, intensity, station; revision history
│   ├── 05_rain_baselines.ipynb         amount + class baselines to beat; writes reports/rain_baselines.csv
│   ├── 06_rain_mlp.ipynb               MLP on the rain residual; writes data/processed/rain_predictions_mlp.csv.gz
│   ├── 07_rain_rnn.ipynb               SimpleRNN over the revision history; writes data/processed/rain_predictions_rnn.csv.gz
│   ├── 08_dry_window_backtest.ipynb    dry-day and 3-day-window decisions, two probability rules, confirm-later policy; writes reports/dry_window_backtest.csv
│   ├── 09_temperature_inputs.ipynb     does forecast temperature help predict rain? current and new temperature inputs, validation first
│   ├── 10_robustness.ipynb             reference rows, dry / wet split, quality flags on/off, loss sweep, honest early stopping, cost, learning curves, SEEPS, season / station mix, learning-rate schedule
│   ├── 11_quantile_mlp.ipynb           19 quantiles from one network (pinball loss): CRPS, reliability, P(≥ 1 mm), validation first
│   └── appendix/A1_temperature_baselines.ipynb   temperature correction (outside scope)
├── data/
│   ├── raw/                  as downloaded, never edited (snirh/, other_historical/)
│   ├── interim/              cleaned/parsed station-hour tables
│   ├── processed/            model-ready features and quality flags
│   ├── external/             third-party reference data (weather_events.csv)
│   └── open_meteo/           Open-Meteo downloads, managed by the extractor
├── tests/                    unit tests (pytest); tests/output/ holds extractor pilot evidence
├── docs/                     extractor manual, extraction plan, project decisions
├── reports/                  extractor validation reports and summary tables
├── extract_open_meteo.py     Open-Meteo extractor (with config.json and logs/)
└── stations_meteorologica*.csv   station catalogues (national / 96 in use)
```

The extractor, `config.json`, `logs/`, `reports/`, `tests/output/`, `data/open_meteo/`, `Test_Évora.csv` and the station catalogues stay at the repository root because the extractor resolves its paths from there. Its manual is [docs/open_meteo_extraction.md](docs/open_meteo_extraction.md).

## Historical setup

Python 3.9 or newer for the package (pandas ≥ 2.2 is installed automatically); the results were produced with Python 3.13, which `requirements-lock.txt` needs. Create a virtual environment and install the package in editable mode, so code, notebooks and scripts can `import dlnn`:

**macOS / Linux**

```bash
cd path/to/DLNN_2epoch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks,dev,dl]"
```

**Windows (PowerShell)**

```powershell
cd path\to\DLNN_2epoch
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks,dev,dl]"
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. The extras are optional: `notebooks` adds matplotlib and Jupyter, `dev` adds pytest and ruff, `dl` adds TensorFlow/Keras for the neural networks (notebook 06 onwards). `pip install -e .` alone is enough for the scripts and the extractor. `requirements.txt` is kept for the extractor's original setup. `requirements-lock.txt` pins the exact versions the results were produced with (Python 3.13, TensorFlow 2.22, Keras 3.16, numpy 2.5.5, pandas 3.1.2); install it with `pip install -r requirements-lock.txt` followed by `pip install -e . --no-deps` to reproduce them exactly. In VS Code or Jupyter, select the `.venv` interpreter as the notebook kernel, otherwise `import dlnn` fails.

## Historical pipeline

All commands work from any folder once the environment is active, because paths come from `dlnn.paths`.

| Step | Command | Output |
|---|---|---|
| 1. Download SNIRH observations (network) | `python scripts/download_snirh.py` | `data/raw/snirh/` |
| 2. Download Open-Meteo forecasts (network, quota) | `python extract_open_meteo.py extract --models ecmwf_ifs025` | `data/open_meteo/forecast/` (see the [extractor manual](docs/open_meteo_extraction.md)) |
| 3. Parse SNIRH | `python scripts/parse_snirh.py` | `data/interim/snirh_hourly.csv.gz` |
| 4. Clean ECMWF | `python scripts/clean_ecmwf.py` | `data/interim/ecmwf_ifs025*` |
| 5. EDA | `notebooks/01_eda.ipynb` | analysis |
| 6. Outliers and quality flags | `notebooks/02_outliers.ipynb` | `data/processed/snirh_quality_flags.csv` |
| 7. Forecast vs observations, rain features | `notebooks/03_forecast_vs_reality.ipynb` | `data/processed/rain_daily_features.csv.gz`, `rain_3h_features.csv.gz` |
| 8. Rain model table | `python scripts/build_rain_table.py` | `data/processed/rain_daily_model.csv.gz` |
| 9. Rain verification | `notebooks/04_rain_verification.ipynb` | analysis |
| 10. Rain baselines | `notebooks/05_rain_baselines.ipynb` | `reports/rain_baselines.csv` |
| 11. Rain MLP | `notebooks/06_rain_mlp.ipynb` (set `RUN_TUNING = True` to redo the ~20-minute search) | `data/processed/rain_predictions_mlp.csv.gz` (test), `data/processed/rain_validation_mlp.csv.gz` (out-of-fold), `reports/rain_mlp_scores.csv`, `reports/rain_mlp_comparisons.csv`, `reports/rain_mlp_seeds.csv`, `reports/rain_mlp_tuning.csv` |
| 12. Rain SimpleRNN | `notebooks/07_rain_rnn.ipynb` (needs step 11's predictions; `RUN_TUNING = True` redoes the ~10-minute search) | `data/processed/rain_predictions_rnn.csv.gz` (test), `data/processed/rain_validation_rnn.csv.gz` (out-of-fold), `reports/rain_rnn_scores.csv`, `reports/rain_rnn_seeds.csv`, `reports/rain_rnn_tuning.csv` |
| 13. Dry-window backtest | `notebooks/08_dry_window_backtest.ipynb` (needs steps 11–12 and 16, including the out-of-fold MLP and quantile-MLP predictions) | `reports/dry_window_backtest.csv` |
| 14. Temperature inputs | `notebooks/09_temperature_inputs.ipynb` (~15 minutes; needs step 11's `reports/rain_mlp_tuning.csv`) | `reports/rain_temperature_scores.csv`, `reports/rain_temperature_comparisons.csv` |
| 15. Robustness checks | `notebooks/10_robustness.ipynb` (~15 minutes; needs steps 11–12's predictions and tuning files) | `reports/robustness.csv` |
| 16. Quantile MLP | `notebooks/11_quantile_mlp.ipynb` (~10 minutes; needs step 11's predictions and tuning file) | `reports/rain_quantile_scores.csv`, `data/processed/rain_predictions_quantile.csv.gz` (test quantiles), `data/processed/rain_validation_quantile.csv.gz` (out-of-fold probabilities) |
| Appendix | `python scripts/build_temperature_table.py`, `notebooks/appendix/A1_temperature_baselines.ipynb` | `data/processed/temperature_hourly.csv.gz`, `reports/temperature_baselines.csv` |

Steps 3–16 make no network requests. All derived data is committed, so you can open the notebooks without running steps 1–4 or 8. To re-run a notebook from the command line: `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb`.

## Tests and linting

The full suite includes actual neural fits. For the no-new-training delivery, the verification record lists the regression command that deselects those five cases and links the earlier full-suite evidence.

```bash
pytest          # unit tests for rain categories, SNIRH parsing and quality flags
ruff check src scripts tests
```

## Data conventions

- **Time:** everything is UTC. SNIRH stamps each value at the **end** of its hour, so SNIRH temperature at hour *T* (an hourly mean) is compared with the forecast at *T−1*; the model table also carries the forecast at *T*. Rain is joined on the same timestamp.
- **ECMWF resolution:** rain is a 3-hour total spread evenly over 3 hours; at leads 6–7 the 01–06 and 13–18 UTC blocks are 6-hourly. Use `dlnn.features.block_3h` and `rain_day` to aggregate. Temperature is 3-hourly, interpolated to hourly.
- **ECMWF cleaning (`dlnn.ecmwf`):** the full period is kept. Hours before the archive starts (2024-02-02 22:00, one day later per lead) stay blank. Interior gaps at leads ≥ 1 are filled with the mean of the neighbouring leads (k−1, k+1, never lead 0), rounded to 0.1, and marked in `<column>_filled`. In practice this covers lead-5/7 precipitation for 129 hours from 2026-04-17 13:00. Lead-0 precipitation's 243-hour gap from 2024-02-19 stays blank. Nothing is clipped, dropped or interpolated in time.
- **Observation quality:** apply `dlnn.snirh.apply_quality_flags` before training. It removes the readings flagged `exclude` in `data/processed/snirh_quality_flags.csv` (5 temperature hours; about 25k rain hours, mostly dead-gauge months).
- **Splits:** split by time (last 12 months as test; the 8 days before it, 23–30 Sep 2025, are `split = 'gap'` and used by neither side; month-blocked validation with a gap of at least 8 days), hold out whole grid cells if holding out stations, and never use observations newer than the forecast's issue time as inputs. Details in `notebooks/01_eda.ipynb` §8. Validation folds are whole months spread across the training period rather than one late block, so every fold mixes seasons; the test year is strictly later than all training data.
- **Test-set use (disclosed):** the test year was scored more than once during development. (1) The MLP's inputs were changed once after a test evaluation (the raw forecast in mm was added so the linear comparison A3 is fair), then the setting was re-tuned on validation only. (2) The 8-day train/test gap was added later, and all models were re-tuned and re-scored. (3) Further diagnostics were then scored on the test year: the linear Huber model (A4) and the 2 × 2 loss × architecture design, "keep zero" variants, per-season tables, seed repeats, total-rain and wet-day frequency, and the confirm-later triggers. The "keep zero" idea itself came from a test-year diagnostic. (4) Notebook 09 (temperature inputs) fixed its decision rule on validation before scoring the test year once. (5) Notebook 10 scores the test year for reference rows, with and without the quality flags, and for the MLP with inner early stopping; its loss sweep uses validation only, and nothing is chosen from the test year. (6) Notebook 11 (quantile MLP) reuses notebook 06's architecture without new tuning, shows validation first and scores the test year once; notebook 08 then uses its probability as one more decision rule, with the rule (P < 0.5) fixed in advance. Notebook 11 was then scored on the test year a second time, after its early stopping was moved to an inner block of training months and the dressed-MLP and lagged-ensemble references were added; both changes came from a review of the method, not from the test scores, and the probability was switched from the share of quantiles to an interpolated CDF. Each of these is therefore shown first on out-of-fold validation predictions (notebooks 06–07) or on the training period (notebook 08), and a conclusion is drawn only where validation and test agree. No setting or threshold was ever chosen on test.
- **Intervals:** `dlnn.bootstrap.DayBootstrap` resamples whole days (stations on one day share the weather) or, with `block_days=7`, whole weeks (storms last several days; more cautious). Notebooks 04 and 06–08 report both.
- **Rain categories (`dlnn.features`):** hourly dry / light < 2.5 / moderate < 7.6 / heavy < 50 / violent ≥ 50 mm/h; 3-hour block totals dry < 0.5 / light < 2.5 / moderate < 7.5 / heavy ≥ 7.5 mm; daily dry < 1 / light < 10 / heavy < 20 / very_heavy ≥ 20 mm.
- **Temperature model table (`dlnn.temperature`, appendix):** one row per station-hour at the 13 forecast stations with a temperature sensor; target `temp_c`, inputs `temp_lead{k}_tm1` / `temp_lead{k}_t` / `precip_lead{k}` for leads 0–7, time harmonics, location; `grid_cell` for grouped splits; `split` = train (Feb 2024 – Sep 2025) / test (Oct 2025 – Sep 2026). Baselines to beat at lead 1 in the test year: raw forecast 1.05 °C, best linear correction 1.02 °C.
- **Rain model table (`dlnn.rain`, the main task):** one row per station-day (00–24 UTC) at 95 stations; targets `obs_mm` (residual = observed − forecast) and `obs_class` (dry / light / heavy / very_heavy); inputs per lead: daily total, eight 3-hour blocks, regional mean, forecast temperature (mean, max, min, previous day's mean); antecedent observations `obs_mm_d{j}` (built and leak-safe, but used by no model: the 76 stations without telemetry publish them months late). A lead-*k* model may use runs *k*..7 and `obs_mm_d{j}` with *j* ≥ *k*+1 only. `forecast_features(d, k)` returns exactly the inputs a lead-*k* model may use. Baselines to beat at lead 1 in the test year: amounts MAE 1.33 / RMSE 3.09 mm/day (linear regression on the residual); classes macro-F1 0.60 and ETS 0.49 for ≥ 10 mm (logistic regression). Errors are signed observed − forecast.
  - **MLP** (`06_rain_mlp.ipynb`, month-blocked folds, Huber loss): lead-1 test MAE 1.22 / RMSE 3.05; beats linear regression on MAE at every lead on validation and test (intervals exclude zero; seed spread ≤ 0.02 mm/day); on RMSE it is better at short leads but worse at leads 6–7 on validation and leads 4 and 7 on test. In a 2 × 2 design, the Huber loss is the largest factor; the hidden layers add 0.05–0.07 mm/day at leads 1–3 only. A linear Huber model that keeps 0 mm forecasts at 0 matches the MLP's MAE (the MLP keeps a lower RMSE at leads 1–3). Huber-trained models under-forecast total rain at long leads (MLP 0.70 of observed at lead 7); level with linear regression in winter; very heavy days remain under-forecast.
  - **SimpleRNN** over the revision sequence (`07_rain_rnn.ipynb`): lead-1 MAE 1.24 / RMSE 3.07; slightly behind the MLP at every lead on validation and test (about 0.02 mm/day over 5 seeds); an RNN gain above 0.05 mm/day is ruled out at every lead.
  - **Dry-window backtest** (`08_dry_window_backtest.ipynb`, < 1 mm/day and < 5 mm): networks plan slightly better days, but individual gains are mostly within chance; re-checking doubtful dry forecasts at lead 1 cuts rain-affected planned days against an equally cautious lead-3 rule in both the test year (179 vs 207) and the training period (537 vs 692); revision history, the MLP's corrected amount, the classifier and regional rain pick the days to re-check about equally well, the raw amount alone less reliably. The quantile MLP's P(≥ 1 mm) decides about as well as a logistic classifier on the same inputs, and is the best trigger for choosing which days to re-check (test year 155 vs 179 rain-affected planned days for the revision history, beyond chance; training period 520 vs 537, within chance). Decisions use the Previous Runs archive, so a lead-*k* day is assembled from runs issued during day D − *k*, not from one issue-time run.
  - **Temperature inputs** (`09_temperature_inputs.ipynb`): forecast temperature is strongly related to rain (the share of forecast-wet days that verify drops from 82% on the coolest days to 48% on the warmest), but the current inputs (daily mean, max − mean) improve the MLP by at most about 0.01 mm/day at leads 1–3 and do not help the linear regression; four further features (daily range, day-to-day change, run-to-run revision and spread; `dlnn.rain.temperature_features`) made validation worse and were not adopted.
  - **Robustness** (`10_robustness.ipynb`): a lookup table of the median observed rain by forecast amount × regional rain beats linear regression on MAE but predicts only 29–80% of the rain; the MLP beats it at leads 1–5 on validation and loses at lead 7. Observed-dry days account for about all of the MLP's MAE gain over linear regression (94–137%): the MLP removes false rain, it does not forecast wet-day amounts better. Scored without the quality flags (479 more test days), every method is worse (raw lead-1 MAE 1.59 → 1.70) but every comparison holds. The loss sets a trade-off: a smaller Huber δ or the pinball (median) loss lowers the MAE but keeps less rain (lead-7 total-rain ratio 0.69 at δ = 5, 0.48 at δ = 1); δ = 5 is kept (validation only, reported). With early stopping on an inner block of each fold's training months, notebook 06's validation MAE was optimistic by up to 0.04 mm/day at leads 1–4, and the MLP still beats linear regression at every lead on validation and test. Cost: the MLP has 1,793 parameters and trains in about 2 s per fold on a laptop CPU (linear regression: 15 parameters, 3 ms); the SimpleRNN 1,329 parameters, 2.3 s. On **SEEPS** (a categorical rain score, dry / light / heavy), no correction beats the raw forecast: the MLP is within ±0.035 of it at leads 1–5 and clearly worse at leads 6–7 (validation 0.81 vs 0.56 at lead 7), because it forecasts a little rain on days that stay dry (≤ 0.2 mm on 30% of days at lead 7 vs 69% observed); keeping 0 mm forecasts at 0 halves the gap. The corrections improve amounts, not the rain category. The test year scores worse than validation mainly because of its weather: 24% wet days against 16%, and a winter twice as wet; re-weighted to the training season mix, the raw lead-1 test MAE falls from 1.59 to 1.23 (validation 1.00), while telemetry and other stations show the same MLP gain. A `ReduceLROnPlateau` learning-rate schedule changes validation MAE by at most 0.004 mm/day, so the fixed rate is kept.
  - **Quantile MLP** (`11_quantile_mlp.ipynb`): the same network predicts 19 quantiles of the day's rain (pinball loss, outputs that cannot cross), with early stopping on an inner block of training months. As a probabilistic forecast it adds nothing over **notebook 06's MLP dressed with a lookup of its errors**: validation quantile-approximated CRPS 0.640 vs 0.630 at lead 1 (worse at every lead, beyond chance at leads 3, 4 and 7), level on test. Both beat the lookup table on the raw forecast and the lagged raw ensemble, and their CRPS is about 20–25% below the best one-number forecast. The quantile MLP's intervals are calibrated (88–93% of test days inside the central 90% interval), but its rain probabilities are too low (validation P(≥ 5 mm) 0.04–0.06 against 0.08 observed). A first version stopped early on the scored fold, which made validation CRPS optimistic by 0.03–0.06. So the probabilistic forecast to report is the dressed MLP; the quantile MLP is a tested alternative that did not add skill.

## Documentation

- [docs/open_meteo_extraction.md](docs/open_meteo_extraction.md): extractor manual (setup, tests, quotas, approval state)
- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md): latest decisions for the Open-Meteo data gathering
- [docs/open_meteo_extraction_plan_v2.md](docs/open_meteo_extraction_plan_v2.md): original extraction plan
- [reports/](reports/): extractor validation reports
