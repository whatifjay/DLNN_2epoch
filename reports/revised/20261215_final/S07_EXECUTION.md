# S07 standalone execution and recovery

Prepared against provisionally accepted S06 artifact commit `9060a11`, resumed from `315a1e0`. The user executes all numerical workloads. Preparation tests use temporary data and tiny one-epoch checks; they do not execute a production S07 stage.

## Start from a normal VS Code PowerShell terminal

From the `DLNN_2epoch` repository root, using the existing isolated environment:

```powershell
& .\.venv\Scripts\python.exe -u .\scripts\run_final.py --config .\configs\agro_rain_final.json --through S07
```

This command has **not** been executed by Codex. It checks the original input inventory/environment, reuses compatible S01–S06 evidence, requires independent provisional S06 acceptance, then runs probabilistic → agricultural → robustness computation and presentation notebooks **11 → 08 → 10**. It stops at S07. No network acquisition, Git actions, temperature notebook09 or appendix execution is included.

Do not change the S06 profile, shared training configuration, selections or source during a run. The default configuration remains `proof_of_concept`. All earlier configuration fields and the frozen training contract remain unchanged.

## Budget and scope

Read-only inventory (does not start fitting, inference or a production stage):

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_final.py --config .\configs\agro_rain_final.json --plan-s07
```

Default provisional inventory:105 quantile OOF jobs,21 quantile final jobs and315 robustness jobs. Ninety robustness jobs exactly match completed S06 fits and are reused. Therefore351 new jobs /681 `model.fit` calls remain before the first S07 run. Quantile and robustness repeat count is1 for provisional, preserving all three protocols, seven quantile leads, five OOF folds and all original robustness loss/schedule variants. The full profile retains three quantile/robustness repeats and five final members. Full S06 and full S07 scientific acceptance remain pending.

Measured S05 median probe/refit time is18.65seconds. Applying that rate to the new job inventory gives about0.88hours at two workers **as a scale reference only**. Quantile convergence, LR schedules, bootstrap tables, weight-reload inference and presentation can take longer. No new timing probe was launched. Preserve the measured ceiling:two independent CPU workers, each2 intra-op /1 inter-op /OMP2 threads. No paid/cloud compute.

- Quantiles:original19 noncrossing outputs,5–95%, log1p amount / pinball loss; S06-selected hidden architecture; internal epoch selection followed by fresh outer refit. Final epochs freeze before holdout inference; fresh development members use the original seed schedule and average quantiles in mm.
- Original raw/point, lookup, dressed-MLP and lagged-run references remain. Quantile-approximated CRPS, exact ensemble CRPS, Brier skill, quantile/probability reliability, gauge-rounded90% intervals, median/mean summaries and SEEPS retain their original definitions.
- Dressing on OOF validation uses **this outer fold's training-only internal stopping predictions**. Pooling other outer folds can include scored labels or future B labels and is rejected. Internal stopping labels selected epochs, so calibration optimism is explicitly disclosed. Test dressing uses development OOF; B warm-up gaps remain unavailable.
- Agriculture retains1mm/day and5mm/day sensitivity, P<0.5, natural and equal-count rules, original trade-off counts, confirm-later policies, six triggers and50-draw random reference. Three-day windows use lead1 atD, lead2 atD+1, lead3 atD+2, with common partition and OOF fold. The primary window rule requires each day<1mm; sensitivity requires **window total<5mm**. Counts of unavailable windows are saved. Extremes remain evaluated. Daily archive aggregates are retrospective, not one issue-time forecast.
- Robustness retains reference/dry-wet/lookup comparisons, QC on/off, six-loss sweep, stopping isolation, measured cost, saved learning curves, SEEPS, season/station mix and the original LR schedule. Compatible S06 fits, weights and histories are reused. QC diagnostics infer with saved MLP weights and never retrain on unchecked observations; invalid/sentinel targets remain invalid.
- Original notebook10's comparison against stopping on the scored fold is explicitly **not applicable** to revised protocols:that regime violates the frozen safeguards. Its historical result remains untouched. Revised masks are audited instead; no contaminated experiment is launched. The original temperature work remains historical. This applicability decision is recorded in the robustness scope table, not silently omitted.

All S07 validation diagnostics are report-only. No S07 loss, probability or holdout result changes the frozen S06 settings or the later full-run settings. Prior historical and additional provisional holdout exposure remain disclosed limitations.

## Files and monitoring

Provisional reports/logs/checkpoints:
`reports/revised/20261215_final/proof_of_concept/`.

Provisional prediction tables:
`data/processed/revised/20261215_final/proof_of_concept/`.

Compatible custom quantile/schedule fits:
`reports/revised/20261215_final/s07_fit_cache/`.
Unchanged point-fit caches remain in the original `fit_cache/`.

```powershell
$run = '.\reports\revised\20261215_final\proof_of_concept'
Get-Content "$run\S07_execution.log" -Tail 25 -Wait
```

In a second terminal, these commands only read state:

```powershell
$run = '.\reports\revised\20261215_final\proof_of_concept'
Get-Content "$run\runner_state.json" | ConvertFrom-Json | Format-List
Get-Content "$run\s07_progress.jsonl" -Tail 5
if (Test-Path "$run\s07_failures.jsonl") { Get-Content "$run\s07_failures.jsonl" -Tail 2 }
Get-ChildItem .\reports\revised\20261215_final\S07_worker_*.log | Select-Object Name,Length,LastWriteTime
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_final.py|multiprocessing.spawn' } | Select-Object ProcessId,ParentProcessId,CommandLine
```

The root OS lock is shared with both S06 profiles. A duplicate runner or surviving worker is rejected. A stale lock file is harmless; do not delete it.

## Interruption and completion

Press Ctrl+C once, wait for the owned workers to exit, then use the exact start command again. Per-fit arrays/metadata commit atomically; valid finished fits are reused, unfinished fits retry. Each completed scientific substep has a source/config/dependency fingerprint and hashes of its outputs and referenced caches:

1. `S07_11_probabilistic.json`
2. `S07_08_agriculture.json`
3. `S07_10_robustness.json`

A mismatch fails visibly. Preserve and inspect the evidence; never delete markers, caches or frozen selections to force a rerun. If only a presentation notebook fails, the compatible computation checkpoint is reused and presentation retries.

Completion requires the standalone process to exit0, runner state`complete` / through`S07`, `S07_proof_of_concept.json` and matching `S07_notebooks.json` (three fully executed notebooks, zero unhandled cell errors). Marker presence alone is insufficient. No root full `S07_verified.json` is written by the provisional profile.

```powershell
$run = '.\reports\revised\20261215_final\proof_of_concept'
Get-Content "$run\runner_state.json" | ConvertFrom-Json | Select-Object state,through,stage,profile,finished_utc,error
Get-Item "$run\S07_proof_of_concept.json","$run\S07_notebooks.json"
```

After the user completes this command, the agent must audit actual S07 predictions, scores, eligibility/window counts, freezes, caches and executed notebook hashes before accepting/committing provisional results. Full-budget acceptance, S08 handover and S09 delivery remain pending. A later full run uses `configs/agro_rain_full.json` only after full S06 execution and independent acceptance; no full run is authorized inside Codex.
