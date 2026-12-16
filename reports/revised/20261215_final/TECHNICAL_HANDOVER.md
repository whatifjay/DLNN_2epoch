# AgroRain: provisional technical handover

This handover supports the team's report on whether the original MLP and SimpleRNN can correct ECMWF daily rainfall forecasts in the Alentejo. **S06 and S07 are accepted only at the provisional budget. Full scientific acceptance remains pending.** No additional training is needed for this delivery. A new presentation notebook is deferred at the user's request; all existing notebooks and outputs are preserved. This document supplies evidence to the report author, rather than replacing the five-page academic report.

## Evidence and scope

- Historical C source/results: baseline `751feed631b2a94bd10d820dc93ba7e231095f2f`. Revised branch: `agro-rain/final-revision`.
- Actual S06 artifacts: commit `9060a11`; actual S07 artifacts and shutdown fix: `7e7dd53`. Independent acceptance: [S06](proof_of_concept/S06_ACCEPTANCE.json), [S07](proof_of_concept/S07_ACCEPTANCE.json). Completion markers' original `agent_acceptance_pending` fields describe their creation time; the later acceptance files are authoritative.
- Frozen [training contract](TRAINING_CONTRACT.md), [configuration](../../../configs/agro_rain_final.json), [full-budget configuration](../../../configs/agro_rain_full.json), [run manifest](run_manifest.json), [resolved versions](requirements-resolved.txt) and [input hashes](input_hashes.json).
- S06 used screened architectures, one point repeat and one final member, with the original comparison models. Its 891 fit records comprise 90 reused screening fits, 45 extreme-sensitivity jobs, 630 selected OOF jobs and 126 final members. These are job records; an OOF job includes epoch selection and a fresh outer refit.
- S07 completed 126 quantile jobs and 315 robustness jobs: 351 new jobs and 90 reused. Nineteen noncrossing quantiles cover 0.05–0.95. All original agricultural rules and applicable robustness sections have saved evidence. Full architecture grids, original seed repetitions and multi-member ensembles remain deferred; provisional test scores must not guide later full-run choices.

## Data, quality and features

The UTC target calendar remains **3 February 2024–29 September 2026, 970 days**. SNIRH end-of-hour timestamps define the rain day; absent and invalid values are not zero. Across 102 audited stations, 2,374,560 distinct station-hours were considered. Quality review excluded 24,723 observed precipitation hours across that audit population; overlapping rule counts are not additive. Most inherited exclusions are inferred sensor faults, without maintenance confirmation. See [quality decisions](quality_decisions.csv), [quality review](QUALITY_REVIEW_PREFLIGHT.md), [annual coverage](coverage_annual.csv) and [raw-header inventory](raw_header_inventory.csv).

All 24 approved imputation settings were evaluated without predictive scores. The conservative tie-break selected **12 observed zero hours on each side, at most one eligible missing hour, full dry day** (`h12_n1_dry1`). All settings retained the same nine stations. Five hours were imputed across the 102-station audit; **zero selected-station hours or targets were imputed**. Invalid/excluded outages were ineligible. Other-variable coverage did not eliminate stations. Selection used all-period availability and is retrospective.

| Selected SNIRH station | Complete target days / 970 | ECMWF cell |
|---|---:|---|
| 17L/02UG | 876 | 39.25_-7.75 |
| 21K/01UG | 907 | 38.75_-7.75 |
| 21M/01UG | 912 | 38.75_-7.50 |
| 22F/03C | 970 | 38.50_-8.50 |
| 23F/01UG | 938 | 38.50_-8.50 |
| 23L/01G | 958 | 38.50_-7.50 |
| 25G/01UG | 970 | 38.00_-8.50 |
| 27G/01G | 955 | 37.75_-8.50 |
| 27I/01G | 970 | 37.75_-8.00 |

The nine stations map to **eight actual unique cells** and provide 8,456 complete observation station-days. The aligned audit retains all 8,730 station-days; the common finite rain-only model view has **8,339 station-days on 957 dates**, including three extreme rows (cutoff 50 mm/day). The 117 complete targets absent from the model view have incomplete required forecasts/features. Coverage and exclusions: [station selection](station_selection.csv), [24-setting grid](imputation_grid.csv), [period coverage](coverage_periods.csv), [join coverage](join_coverage.json), [model eligibility](model_eligibility.csv).

For each lead, eight cells × 970 days × 24 hours gives 186,240 expected cell-hours. Valid cell-hours for leads 1–7 are respectively **186,072; 185,880; 185,688; 185,496; 184,272; 185,112; 183,888**. Leads 5 and 7 each contain 1,032 interior missing cell-hours, corresponding to historical cross-lead fills now excluded. Remaining missingness at these leads and the other modelled leads is at the archive boundary. Lead 0 is audit-only. Local raw forecasts were checked; no acquisition was launched. See [forecast coverage](forecast_coverage.csv) and [cell mapping](grid_mapping.csv).

Features preserve the original rain-only formulas: forecast totals and 3-hour detail, permitted forecast revision history, geography and annual harmonics. Regional rain counts each selected cell once and requires all eight. **No temperature, observed rainfall lags, cross-lead fills or new features enter revised training.** Historical temperature analysis remains available. The [feature contract](feature_contract.json) records exact columns and lead availability.

## Protocols, selection and training safeguards

All stations for a target date stay together. The same eligible feature/target population is used across modelled leads. A is a retrospective blocked study: fitting dates may follow evaluated dates. B is chronological expanding validation. C revised uses the historical month split with the same revised data/features/inner-stopping safeguards as A/B. It is not an exact reproduction of C original; changing population, features and safeguards prevents attribution of every difference to the split alone.

| Protocol | Validation station-days / dates per lead | Test station-days / dates per lead | Extreme rows, validation / test |
|---|---:|---:|---:|
| A, `A_b03_g00` | 7,059 / 811 | 1,280 / 146 | 3 / 0 |
| B, `B_expanding` | 1,901 / 224 | 3,100 / 358 | 0 / 2 |
| C revised, `C_month` | 5,168 / 591 | 3,100 / 358 | 1 / 2 |

A's fixed holdout has 146 calendar dates, chosen before fitting using calendar/availability representation, and is shared by all 16 candidates. B/C development ends 22 September 2025, excludes 23–30 September, and tests 1 October 2025–29 September 2026. B's first minimum fitting calendar year is 3 February 2024–2 February 2025; validation begins 11 February after the embargo. Its five scored windows contain 45/45/45/45/44 eligible dates; warm-up has no OOF prediction. C retains the original eight-day month-fold purge. Full masks/counts: [split dates](split_dates.csv.gz), [counts](split_counts.csv), [representation](split_representation.csv), [feasibility](candidate_feasibility.csv) and [freeze](split_freeze.json).

All 16 A candidates are feasible. The table shows matched validation results across two architectures and leads 1/3/7, on the same 6,211 rows / 715 dates. Ratios divide model error by raw error on matched rows; lower is better. Fitting loss includes the validation fold and embargo relative to eligible development, so gap-zero candidates already lose 20% per fitting fold.

| A candidate | Mean MAE/raw MAE | Wet MAE/raw MAE | Wet RMSE/raw RMSE | Fitting-row loss |
|---|---:|---:|---:|---:|
| **A_b03_g00** | **0.82159** | 0.84311 | 0.83757 | 0.20000 |
| A_b03_g03 | 0.86851 | 0.88290 | 0.88103 | 0.53659 |
| A_b03_g05 | 0.86163 | 0.89102 | 0.87382 | 0.66284 |
| A_b03_g08 | 0.91558 | 0.93814 | 0.92318 | 0.80357 |
| A_b07_g00 | 0.85670 | 0.86165 | 0.85268 | 0.20000 |
| A_b07_g03 | 0.83692 | 0.85442 | 0.84715 | 0.37694 |
| A_b07_g05 | 0.87150 | 0.88267 | 0.88869 | 0.47089 |
| A_b07_g08 | 0.85047 | 0.86827 | 0.86241 | 0.59714 |
| A_b14_g00 | 0.85683 | 0.86744 | 0.86251 | 0.20000 |
| A_b14_g03 | 0.85780 | 0.87325 | 0.86964 | 0.30616 |
| A_b14_g05 | 0.85039 | 0.85710 | 0.84320 | 0.37566 |
| A_b14_g08 | 0.85450 | 0.86902 | 0.86259 | 0.47213 |
| A_b28_g00 | 0.84487 | 0.85829 | 0.85305 | 0.20000 |
| A_b28_g03 | 0.84262 | 0.86527 | 0.86758 | 0.26825 |
| A_b28_g05 | 0.84031 | 0.86082 | 0.85662 | 0.31370 |
| A_b28_g08 | 0.87680 | 0.89475 | 0.88143 | 0.38527 |

Winner **A_b03_g00**, exact relative MAE 0.821594941088479; no other candidate is within the frozen 1% tie tolerance. Gap zero won; the study does not demonstrate a benefit from extra embargo. See [screening](A_screening.csv), [same-row metrics](screen_matched_metrics.csv) and [selection](A_selection.json). A uses more available training dates and a different test population; its scores cannot establish superiority for future forecasting.

The provisional architecture for every protocol is MLP: **32 units, 2 layers, dropout 0.2, Huber**; SimpleRNN: **16 units, dense 32, dropout 0, Huber**. Adam LR 0.001, Huber delta 5, L2 0.0001, batch 512, cap 300 epochs, patience 15. Normalization is fitted on inner-fit rows; internal stopping determines epochs; a fresh outer model then fits all permitted outer-training rows. Final provisional prediction uses one fresh development member at the median chosen epoch. Quantile training preserves the approved architecture rules and pinball loss. No outer scored rows reach callbacks. **Retain extreme targets in training** for A/B/C: the exclusion sensitivity lacks adequate extreme support. Architecture/policy manifests were frozen before final scores: [architectures](proof_of_concept/point_architectures.json), [point selection](proof_of_concept/point_selection.json), [extreme sensitivity](proof_of_concept/extreme_sensitivity.csv), [quantile freeze](proof_of_concept/quantile_selection.json).

## Point forecasts and categories

Errors below are mm/day. A2 is linear regression on the residual. Each row compares methods on identical test keys. All seven leads, validation/test, every amount/category metric and support count are in [exported point scores](handover/point_scores.csv); the table shows representative leads, with unrounded source values retained in the CSV.

| Protocol | Lead | Raw MAE | A2 MAE | MLP MAE / RMSE | RNN MAE | MLP total-rain ratio |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 1.1368 | 0.9572 | 0.8812 / 2.9837 | 0.9290 | 0.8753 |
| A | 3 | 1.2320 | 1.0238 | 0.8996 / 3.1248 | 0.9435 | 0.7834 |
| A | 7 | 1.4238 | 1.3802 | 1.2302 / 3.6422 | 1.2461 | 0.6444 |
| B | 1 | 1.2776 | 1.0625 | 0.9845 / 2.7108 | 1.0196 | 0.9262 |
| B | 3 | 1.4743 | 1.2243 | 1.1224 / 3.1384 | 1.1648 | 0.8833 |
| B | 7 | 1.8899 | 1.8426 | 1.6673 / 4.1072 | 1.6857 | 0.6624 |
| C revised | 1 | 1.2776 | 1.0625 | 0.9732 / 2.6830 | 1.0138 | 0.9090 |
| C revised | 3 | 1.4743 | 1.2243 | 1.1209 / 3.0970 | 1.1461 | 0.9138 |
| C revised | 7 | 1.8899 | 1.8426 | 1.6686 / 4.0802 | 1.7162 | 0.6805 |

![Provisional test MAE and total-rain trade-off by protocol](handover/point_test_tradeoff.png)

The MLP reduces test MAE against raw and A2 at all seven leads and has lower test MAE than the RNN. The RNN difference is often uncertain: for A lead 7, RNN minus MLP MAE is +0.0158, with paired week interval [-0.0092, 0.0365]. This does not establish a universal neural ranking. [Point comparisons](proof_of_concept/point_comparisons.csv) retain day/week intervals and population sizes.

**Negative results matter.** B lead-7 validation MLP MAE is 1.4734 against A2's 1.4314; wet MAE is 5.3434 against 4.6503. On A test lead 7, 156.3% of the net MLP/A2 MAE gain comes from dry days: wet-day deterioration offsets some dry-day benefit. B/C test lead-7 MLP rain ratios are only 0.6624/0.6805. Lower MAE does not establish better storm amounts, total rainfall or every score. RMSE can be worse than A2 (B test lead 7: 4.1072 vs 4.0420).

Amount strata are dry <1, wet >=1, light [1,10), heavy [10,20), very heavy [20,50), extreme >=50 mm/day; legacy daily class metrics retain the original four classes with very heavy >=20. No extreme is removed from scoring. A test has zero extreme rows; B/C have only two. Observed-only contains all selected targets; imputed strata are empty, rather than evidence of imputation performance. Signed mean error is **observed minus forecast**; total-rain ratio is predicted/observed. MAE skill = 100 × (1 − model MAE / matched raw MAE), undefined for zero baseline error. NaN/undefined reasons remain in exported scores.

Classification needs its own assessment. Test MLP macro-F1 at leads 1/7 is A 0.4330/0.3312, B 0.5864/0.3562, C 0.5922/0.3557; ETS >=10 mm is A 0.1623/0, B 0.4559/0.0627, C 0.4521/0.0501. SEEPS uses fold-training climatology and its original 0.2 mm dry threshold, not the 1 mm working-day rule. On B/C test lead 7, raw SEEPS is 0.5740, versus MLP 0.7706/0.7408 (lower is better), on 2,272 climate-eligible rows rather than all 3,100. See [classifiers, POD/FAR/ETS/BSS](proof_of_concept/class_scores.csv), [SEEPS and support](proof_of_concept/robustness_seeps.csv), [station/season/telemetry slices](proof_of_concept/point_slices.csv) and [dry/wet contribution](proof_of_concept/robustness_dry_wet.csv).

## Probabilistic and agricultural findings

Primary distribution score is the existing quantile-approximated CRPS, lower is better. There is **no consistent quantile-MLP advantage over simpler probabilistic references**. At lead 1, quantile/dressed/lookup test CRPS is A 0.6851/0.6490/0.7049, B 0.8648/0.8853/0.8123, C 0.8386/0.7670/0.8123. Validation quantile/dressed/lookup CRPS is A 0.7631/0.7579/0.7220, B 0.6991/0.6815/0.6736, C 0.6794/0.7672/0.7020. These mixed results do not justify selecting a new winner from test.

Quantile-MLP central 90% interval coverage at test leads 1/7 is A 90.00%/94.30%, B 91.00%/92.90%, C 91.74%/92.61%. Coverage alone is not distribution skill. Lead-1 Brier skill for >=1 mm is positive (A/B/C 0.6325/0.7123/0.7136); reference climatology is trained on the relevant fitting population. Preserve >=5 mm diagnostics and probability/quantile reliability. See [all seven-lead probability scores](handover/probabilistic_scores.csv), [paired CRPS comparisons](proof_of_concept/probabilistic_comparisons.csv), [probability reliability](proof_of_concept/probability_reliability.csv), [quantile reliability](proof_of_concept/quantile_reliability.csv) and [reference support](proof_of_concept/probabilistic_support.csv). At lead 7 the lagged raw reference has one member and is degenerate; it is not a full meteorological ensemble.

The original agricultural rules remain **each of three days <1 mm**, and the sensitivity rule **three-day total <5 mm**. The second rule is not “each day <5 mm”. Windows require consecutive dates, identical partition and identical OOF fold; missing dates are not joined across. Counts are station-window starts, with overlapping windows, not independent weather events.

| Protocol | Validation evaluated / unavailable starts | Test evaluated / unavailable starts |
|---|---:|---:|
| A | 2,992 / 4,067 | 1,172 / 108 |
| B | 1,809 / 92 | 3,056 / 44 |
| C revised | 4,814 / 354 | 3,056 / 44 |

Confirm-later comparisons must match caution/accepted-day counts. On A test, MLP confirm-if-unstable and equally cautious lead-3 both accept 1,008 station-days: 24 vs 25 rain-affected, paired week difference -1 [-4, 2], so the advantage is uncertain. On B test they both accept 2,261: 49 vs 60 rain-affected, difference -11 [-24, -1]. C test difference is -8 [-18, 0]. Quantile-trigger differences versus revision-history triggers are also mixed: A test 0 [-3, 3], B -8 [-18, -1], C -9 [-20, -1.975], while C validation is +1 [-2.025, 5]. These are retrospective decision-support associations, not proof of operational savings. Full accepted/rain-affected/usable-excluded trade-offs: [daily rules](proof_of_concept/agriculture_daily.csv), [three-day rules](proof_of_concept/agriculture_windows.csv), [coverage](proof_of_concept/agriculture_window_coverage.csv), [confirm policies](proof_of_concept/agriculture_policies.csv), [triggers](proof_of_concept/agriculture_triggers.csv), [matched planning curves](proof_of_concept/agriculture_tradeoffs.csv).

The archived daily forecast aggregates can incorporate runs issued during the nominal issue day. They are not guaranteed to have existed as one run at the start of that day. Matched-day ranking can use retrospective outcomes to compare equal caution; it is not an advance decision policy.

## Existing robustness and limits

The [scope ledger](proof_of_concept/robustness_scope.csv) accounts for every original section. Reference rows/dry-wet, QC on/off evaluation, the six-loss sweep, SEEPS, season/station mix and the learning-rate callback have outputs. Actual training cost/histories are reused. The historical scored-fold early-stopping experiment is explicitly not applicable: revised models already use inner stopping. The [stopping audit](proof_of_concept/robustness_stopping_audit.csv) finds zero scored overlap. QC sensitivity evaluates frozen clean-trained models; it is not a retrained no-QC study. Temperature remains historical.

The LR-schedule validation MAE difference versus fixed LR spans -0.0128 to +0.0104 mm/day across nine protocol/lead cases; direction varies. A lead-7 week interval is [0.0011, 0.0197], while C lead-7 is [-0.0126, -0.0009]. No schedule change is adopted after scoring. Loss, time, parameter counts, curves and mix are in [loss sweep](proof_of_concept/robustness_loss_sweep.csv), [schedule](proof_of_concept/robustness_schedule.csv), [cost](proof_of_concept/robustness_cost.csv), [curves](proof_of_concept/robustness_curves.csv), [QC sensitivity](proof_of_concept/robustness_quality_flags.csv) and [mix](proof_of_concept/robustness_mix.csv).

Limits to carry into the report:

1. Single-repeat/member provisional budget; full grids and seed stability are untested here. Full-budget scientific acceptance stays pending.
2. Nine retrospectively selected stations/eight cells do not represent every Alentejo location. No geographically held-out claim is supported.
3. Historical B/C test exposure and new provisional holdout exposure preclude a pristine external-test claim. A/B tests overlap and are not independent replications; B/C share the same final development data and test keys.
4. A is retrospective and gap-zero; B is the relevant chronological validation check and has a smaller, different OOF population. Raw relative skill does not erase population differences.
5. Rare extremes, inherited inferred QC exclusions, archive gaps and retrospective station selection constrain conclusions. Empty/undefined strata must remain visible.
6. Dressed-MLP OOF calibration uses internal stopping predictions from outer-training data; selecting the stopping epoch on those targets can cause optimism. It is not an independently cross-fitted calibration experiment.
7. Paired day/week bootstrap respects actual calendar blocks. Acceptance recalculated point/probability/window metrics but did not independently regenerate the saved bootstrap endpoints. Overlapping windows and multiple comparisons limit certainty.
8. Retrospective agricultural thresholds do not establish agronomic suitability, executable issuance-time decisions, profit or causal benefit.

## Reproducibility, files and team actions

Use the existing repository `.venv`: recorded Python 3.12.2, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.5, pandas 3.1.2; revised kernel `agro-rain-final`. The historical Python-3.13 lock is preserved separately. Run from repository root in PowerShell:

```powershell
# Read-only: requires all accepted S01-S07 checkpoints; missing/incompatible work is an error.
& .\.venv\Scripts\python.exe .\scripts\run_final.py --config .\configs\agro_rain_final.json --verify-only

# Optional cheap re-export of saved-score tables and figure. No training or inference.
& .\.venv\Scripts\python.exe .\scripts\export_handover.py --config .\configs\agro_rain_final.json
```

The [export manifest](S08_exports.json) pins source-score hashes, all seven checkpoint hashes and export hashes. The verification command checks original input inventory/hashes, environment, scientific fingerprints/caches, acceptance and executed notebook hashes without changing acceptance files or notebooks. Do not rerun the old S06 acceptance writer after S07: its timestamp changes an S07 dependency. Do not delete caches to make verification pass.

Git previously normalized some recorded CRLF/mixed-ending files, which would break hash-compatible reuse after checkout. The delivery adds `.gitattributes` byte-preservation rules and re-stores the **actual existing working-file bytes**, including source inputs, scientific modules and generated evidence. No values, algorithms, fitted results or working files are converted. Use the delivered revision rather than an older normalized checkout for exact-byte verification. The Git delivery record pins that correction; it does not imply a fresh-environment retraining reproduction.

Existing executed revised notebooks are under [`notebooks/revised/20261215_final/`](../../../notebooks/revised/20261215_final). Data/QC/features/splits: 01–04; point evidence: 05–07; probability/agriculture/robustness: **11 → 08 → 10**. These versions consume verified artifacts for S06/S07; historical root notebooks can fit models and have a separate population. They are not the current delivery quickstart. No notebook is assembled or re-executed in S08. [S08 verification](S08_VERIFICATION.json) records current checks, prior real-neural test evidence and the user's successful compatible restart after the shutdown fix.

Data handover comprises immutable `data/raw/`, `data/open_meteo/`, `data/interim/`, `data/external/`, source catalogue inputs listed in `input_hashes.json`, revised `data/processed/revised/20261215_final/` (including `proof_of_concept/` keyed predictions), this report namespace, `src/`, `scripts/`, `tests/`, configs and executed notebooks. Prediction counts across methods/repeats are not independent observation counts. Original data/results remain in their historical paths and baseline.

The repository is **private**, verified through the authenticated GitHub CLI. A pinned team-accessible dataset path is [data at byte-preserving delivery commit 6e63152](https://github.com/whatifjay/DLNN_2epoch/tree/6e63152d81f4649af8e392a5ad8e5214e270435a/data). This is not a verified public/evaluator-accessible link. The team must confirm redistribution rights and grant evaluator access or arrange an approved archive/link; no visibility change or external data upload has been made. [Git delivery record](S09_DELIVERY.json) identifies the pushed branch, exact SHA, PR and CI status.

Before academic submission the team must confirm group number, exact assignment/deadline cutoff (18 December 2026 is expected, not independently verified), dataset access and course AI/redistribution rules; the third colleague must finish the five-page Arial-11 report. Package source/data/report in the actual group-named ZIP/RAR, verify its contents and accessible link, then submit through the required Moodle/Turnitin process and prepare the defence. The official assignment PDFs/reference index were not present locally. Technical delivery does not certify academic submission.
