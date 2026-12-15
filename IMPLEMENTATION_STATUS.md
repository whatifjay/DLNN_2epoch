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
| S00 | Verified | Isolated branch/environment; TensorFlow 2.22 / Keras 3.16 CPU fits passed (MLP 1.524s, RNN 3.018s / 3 epochs). Baseline **41 tests passed in 27.00s, no skips**; ruff and pip check passed. Explicit kernel installed. 1,086 input hashes and resolved versions recorded in run manifest. | Baseline commit pending below |
| S01 | Pending | Coverage/calendar/quality review and tests. | — |
| S02 | Pending | All 24 imputation configurations, conservative selection, provenance and tests. | — |
| S03 | Pending | Aligned full audit calendar, rain-only feature contract and eligibility. | — |
| S04 | Pending | Freeze and verify A/B/C splits, inner stopping and manifests. | — |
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

## Outstanding blockers

No technical blocker at the verified S00 checkpoint. Both real neural fits and the TensorFlow tests passed. Academic submission and any external dataset publication remain outside authorization; evaluator dataset access needs team confirmation because the repository is private.
