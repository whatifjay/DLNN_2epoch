# AgroRain final revision — implementation status

Approved specification: [AgroRain_Master_Implementation_Plan.md](AgroRain_Master_Implementation_Plan.md), version 1.0, 15 December 2026. Read this entire specification and this status file before resuming after interruption. Never repeat a verified compatible experiment.

## Baseline and preservation

- Baseline: `751feed631b2a94bd10d820dc93ba7e231095f2f` (original C results, source, notebooks and data remain recoverable here).
- Dedicated branch: `agro-rain/final-revision`; remote: `whatifjay/DLNN_2epoch`.
- Initial tracked tree clean. The only untracked input was the user-approved master plan, intentionally included on this branch. No merge is pending. Remote fetched; `origin/main` equals baseline. No Git LFS objects or attributes are tracked.
- No repository `AGENTS.md` found. Read the supplied user instructions, README and `docs/PROJECT_CONTEXT.md`. The latter describes the historical acquisition workload; the newly approved master plan authorizes this modelling revision. Acquisition remains disabled.
- New evidence namespace: `reports/revised/20261215_final/`; new processed outputs: `data/processed/revised/20261215_final/`. Historical global output paths must not be overwritten.

## Slice checkpoints

| Slice | State | Acceptance evidence / remaining work | Commit |
|---|---|---|---|
| S00 | Verified | Isolated branch/environment; TensorFlow 2.22 / Keras 3.16 CPU fits passed (MLP 1.524s, RNN 3.018s / 3 epochs). Baseline **41 tests passed in 27.00s, no skips**; ruff and pip check passed. Explicit kernel installed. 1,086 input hashes and resolved versions recorded in run manifest. | `82d1dfb` |
| S01 | Verified | 102 stations × 970 days, 2,374,560 distinct hours; raw parser matches interim. Coverage/annual/header/other-variable/QC/extreme evidence saved. 25 focused tests and ruff passed; revised notebooks 01/02 fully executed without errors. Input tamper/inventory guard and compatible-restart check passed. | `e94a0d4` |
| S02 | Verified | All 24 configurations executed. Winner `h12_n1_dry1`: 12h context / 1 NaN / dry day. Nine stations, eight cells, 8,456 complete days; no selected targets imputed. 49 focused tests, ruff, revised EDA execution and compatible restart passed. | `d8c3698` |
| S03 | Verified | Nine stations/eight actual cells; 8,730 audit days, 69,840 3h blocks, 8,339 eligible rows/957 dates. Raw forecast hashes/identity/cells/units and duplicate-cell equality verified. 70 focused tests + ruff passed; revised notebooks 03/04 executed; compatible restart passed. | `79b2be5` |
| S04 | Verified | Fixed A test146 dates/1,280 rows; all16 A candidates and B/C feasible. 90 actual folds passed disjointness/embargo/inner checks; original C mask parity verified on revised rows. Five split tests, lint and compatible restart passed. No model holdout score accessed. | Pending slice commit |
| S05 | Pending | All 16 A validation screens and B/C controls; freeze A selection. | — |
| S06 | Pending | Original tuning grids, extreme policy, final seven-lead models. | — |
| S07 | Pending | Probabilistic → agriculture → existing robustness; executed notebooks. | — |
| S08 | Pending | Traceable handover, full checks, reproducibility and data-access status. | — |
| S09 | Pending | Explicit staging, push dedicated branch and PR if permitted; verify remote. | — |

## Execution and decisions

- CPU: Intel i7-1255U, 12 logical processors; RAM approximately 23.7 GiB total; Intel Iris Xe, no supported NVIDIA GPU detected. Free disk approximately 108 GiB. Free RAM is limited, so training must be sequential and bounded.
- Registered Python: 3.12.2. The historical lock was produced for Python 3.13 and includes macOS-only packages; preserve it and install from existing `pyproject.toml` declarations in the new isolated environment, recording actual resolved versions. No global interpreter or environment changes.
- GitHub CLI credentials are available for the current user. Push/PR authority is limited to this dedicated revision branch; no main push, merge, visibility change, external data upload or academic submission.
- Academic reference index and assignment PDFs are not present in the repository/parent inventory. Their exact deadline, group number, redistribution/AI policy and report submission remain team verification items; they do not justify inventing a submission status.
- S00 smoke fits used 1,500 historical development rows and 500 probe rows for 3 epochs, solely to verify execution; these are not revised scientific results. No test predictions or selection scores were produced. See `reports/revised/20261215_final/neural_smoke.json`.
- Actual environment: Python 3.12.2, TensorFlow 2.22.0, Keras 3.16.0, numpy 2.5.5, pandas 3.1.2. Exact resolved versions, input hashes, configuration/seeds and commands are in the versioned run directory. The explicit `agro-rain-final` kernel is installed inside `.venv`.
- Workload has thousands of actual neural fits and will take several hours on local CPU. The short smoke timings include build/trace overhead and cannot establish a precise total; refine using real screening fits. Run fits sequentially with 2 intra-op / 1 inter-op threads.
- S01: full calendar retained, 24 hours per station-day. All 60 original quality decisions reviewed; existing severities retained with inferred-fault wording and limited spatial replication disclosed. Two additional uncertain periods are review-only. 24,723 observed precipitation hours excluded across 102 stations (23,283 in the 96-station forecast catalogue); overlapping rule counts are not additive. 23 post-QC extreme station-days on five dates across all SNIRH stations; these are not final selected-population results.
- Before S02 imputation, nine catalogue stations have >=90% complete days (8,456 station-days). This count is diagnostic, not a selection target. Other-variable coverage and raw header presence are diagnostic only. `absent_rows` refers to parsed interim absence, which includes completely blank raw rows removed by the historical parser.
- S01 notebook attempt 1 failed before executing cells because `python -m jupyter nbconvert` dispatched the global Jupyter executable. Retained both failure logs; corrected to `.venv/Scripts/python -m nbconvert` and both notebooks executed successfully with the isolated kernel. No successful scientific experiment was repeated.
- S02: all 24 configurations retain the same nine qualifying stations. Conservative tie-break selected 12h context / maximum one eligible NaN / full dry day. Five hours filled across all 102 audited stations; zero fills in the selected nine. No predictive scores used. Coverage-only selection is retrospective. The stage evidence distinguishes all-station imputation burden from complete-target-day fractions.
- S02 validation caught a pandas 3 timestamp-resolution assumption during helper development and corrected it to compare Timedeltas. All 32 SNIRH tests passed afterwards (49 focused tests including calendar/features/input guards). The actual 24-grid execution completed once; restart reused its compatible artifacts.
- S03: full 9×970 daily calendar retained; model view has 8,339 common finite rain-only predictor/target rows on 957 dates, including three extreme rows. Temperature and observed lags are retained in audit data but absent from every revised model input. Regional rain counts each selected cell once and requires all eight cells. No cross-lead filled forecast is used; local raw data was inspected before missingness was declared. Original temperature work and all historical global outputs remain unchanged.
- S03 retained failed logs: an exact floating-point test assertion needed a numerical closeness check; a processing attempt exposed mixed date/date-time review fields and was fixed with explicit Timestamp parsing. No model experiment had started. Raw verification notebook 04 is descriptive on chronological development rows; final model holdouts remain unscored.
- S04 fixed A test allocation before training: 146 calendar dates (15.052%), 1,280 eligible station-days; all 16 candidates use identical test dates. Calendar/station-availability marginals only. Actual block/embargo loss, station/year/month/weekday deviations (including zero categories), sample IDs, roles and inner roles are persisted. Minimum support thresholds were frozen before scores; every candidate passes (minimum127 eligible fitting dates /70 inner-fit dates), so no candidate was excluded.
- B first outer fitting calendar window is 2024-02-03–2025-02-02, then an eight-day gap; first validation starts 2025-02-11. Initial forecast gaps leave359 actual eligible fitting dates in fold0; no date was moved to hide missingness. B validation windows have45/45/45/45/44 actual dates; warm-up has no OOF score. C revised exactly matches the original month masks on the actual revised development rows.
- Frozen training procedure: fit normalization only on inner fitting rows while selecting epochs; refit a fresh model on all outer fitting rows for the selected epoch before scoring outer validation. Final holdout predictions use five fresh full-development members at the median inner-selected epoch, consistently across A/B/C, with original seed schedules. This restores all eligible outer fitting data without passing scored rows to callbacks. Architecture/threshold/extreme policy selection remains validation-only.

## Outstanding blockers

No technical blocker at the verified S00 checkpoint. Both real neural fits and the TensorFlow tests passed. Academic submission and any external dataset publication remain outside authorization; evaluator dataset access needs team confirmation because the repository is private.
