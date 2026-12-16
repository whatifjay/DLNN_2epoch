# S06 independent execution and recovery

Status: full S06 scientific execution and acceptance remain pending. The default configuration now selects the user-approved proof of concept; see [S06_PROOF_OF_CONCEPT.md](S06_PROOF_OF_CONCEPT.md). Use the explicit full configuration below for the original complete budget. Read the master plan, orchestration amendment, implementation status and frozen training contract before resuming engineering work. S05 was accepted at `33785ec`; preserved log line endings were normalized at `75978cd`.

## Run from a normal VS Code PowerShell terminal

```powershell
Set-Location -LiteralPath 'C:\Workstation\EDSA\Deep Learning Neural Network\Projecto_2\DLNN_2epoch'
& .\.venv\Scripts\python.exe -u .\scripts\run_final.py --config .\configs\agro_rain_full.json --through S06
$LASTEXITCODE
```

Keep the terminal open and the computer awake with sufficient power. The command uses the existing isolated Python 3.12 environment directly; environment activation is unnecessary. It uses no paid service or network acquisition. Do not start a second copy, manually run model-training notebooks, or change configuration/source during computation.

The runner checks the immutable input inventory and hashes, reuses compatible S01–S05 computational markers, then executes S06. It freezes architectures, the training-extreme policy and final epochs before any revised S06 test inference. It generates actual predictions, recalculable scores, model/cache provenance and the computational `S06_verified.json`, then executes revised notebooks 05, 06 and 07 from those outputs. These notebooks consume results rather than retraining models. Successful notebook execution writes `S06_notebooks.json`; the runner state becomes `complete` only afterwards. The AI must still audit/accept the results on the next orchestration turn.

## Original full-budget estimate at preparation checkpoint7d08ce8

| Experiment family | Total jobs | Compatible completed jobs | New jobs remaining |
|---|---:|---:|---:|
| MLP grid: 36 settings × 3 protocols × 3 leads × 5 folds | 1,620 | 45 S05 + 1 timing probe | 1,574 |
| SimpleRNN grid: 12 settings × 3 protocols × 3 leads × 5 folds | 540 | 45 S05 + 1 timing probe | 494 |
| Selected MLP, exclude extremes from fitting, leads 1/3/7 | 45 | 0 | 45 |
| Selected seven-lead OOF comparisons and extra main-model seed repeats | 990 | 0 | 990 |
| Five full-development members per selected comparison/repeat | 990 | 0 | 990 |
| **Total** | **4,185** | **92** | **4,093** |

The sensitivity's 45 retain-extremes fits are already in the tuning grid. The 990 OOF jobs comprise linear MSE 105, linear Huber 105, MLP MSE/Huber 390, SimpleRNN 285, and rain-only RNN run detail 105. The final-member inventory has the same counts. Main MLP and SimpleRNN have five repeats on leads 1/3/7; repeat zero is reused. Other leads and comparison variants retain their original main-run budget. Selected MLP is an alias of its chosen loss variant, and keep-zero variants derive from existing predictions, so neither causes duplicate fits. Learning curves consume saved histories.

Each new outer-fold job runs an internal epoch probe and a fresh outer refit. Each final-member job runs one fixed-epoch refit. Thus **7,196 `model.fit()` calls remain**, plus inexpensive original statistical/logistic/lookup fits, metrics, bootstrap and presentation work. See `S06_fit_budget.json`. These are neural jobs/calls, not the number of epochs or batches.

The user subsequently interrupted an initial full run after six additional compatible tuning fits. Those caches are preserved in `S06_INTERRUPTION_RECOVERY.json`; the table above is the historical initial estimate.

The two completed representative fits are original-grid validation fits, retained in the normal verified cache: A MLP MSE/128/3/dropout0.2, lead1/fold0, 17.143s; A SimpleRNN Huber/64/dense32/dropout0.2, lead1/fold0, 16.651s. Their internal best epochs were 9 and 13, so these short runs cannot bound longer early-stopping runs. Neither used the holdout. See `S06_representative_fits.json`.

S05's 540 actual job timings averaged 16.772s (MLP) and 27.909s (RNN). On the selected A/B/C subset the averages were 16.838s and 30.515s, with mean refit portions 5.509s and 10.963s. Applying those observed timings to the outstanding inventory gives approximately 10 hours with two workers. Allow roughly **10–20 hours**, potentially longer if selected settings train toward 300 epochs, thermal throttling occurs, or other applications compete for memory/CPU. This is a planning estimate, not an execution result or a compute cap. No approved experiment is reduced to meet it. See `S06_runtime_estimate.json`.

The approved ceiling remains two independent CPU workers, each two intra-op / one inter-op threads and OMP2. A preparation resource check found about 8.16 GiB physical memory free out of 23.67 GiB. No measured evidence justifies increasing concurrency.

## Frozen scientific decisions and original comparisons

- Tuning uses the unchanged 36 MLP and 12 SimpleRNN grids, leads 1/3/7, all five frozen folds, original seed0+fold, residual targets and existing builders. Primary selection pools validation rows per lead and averages MAE/raw MAE across the three leads within protocol/family; the legacy MAE/RMSE composite remains reported. Only validation records may enter selection.
- After architecture selection, compare the selected MLP with/without targets >=50mm in gradient-fitting and outer-refitting rows. Internal stopping and scored validation rows stay unchanged, including extremes. The retain policy reuses the selected grid fits; the omit policy adds 45 actual fits. Both policies' keyed predictions and ordinary/wet/extreme support/errors are retained.
- Conservative implementation rule, declared before S06 test access: exclude fitting extremes only if mean ordinary-condition relative MAE improves by more than 1%, with no deterioration in full-sample relative MAE, wet relative MAE or wet relative RMSE. Otherwise retain all targets. This makes the master's validation-supported ordinary-condition choice explicit; it is not an official meteorological rule. Sparse extreme support remains a limitation. Each protocol applies its chosen policy consistently to its neural variants. Original statistical references use their full relevant fitting population.
- Preserve the original linear MSE/Huber and chosen-architecture MSE/Huber comparisons, A3 same-input least squares, A4/MLP keep-zero variants, standard SimpleRNN and rain-only run-detail SimpleRNN. Preserve raw, seasonal bias, linear, always-zero and original lookup-median references, R0/R1/R2/R3 classifications, train-only frequency thresholds and logistic normalization. No temperature or observed lag enters predictive inputs. Unsupported statistical reference fits fail visibly.
- Fresh selected OOF fits use `100*lead + 1000*repeat + fold`. Final refits use the corresponding member seeds. Each method/lead's final epoch is the floor of its median base-repeat inner best epochs, at least one, frozen before inference and shared across extra seed repeats. Average member residuals, add raw rain, then clip to zero; do not average already-clipped member amounts.
- Internal stopping predictions from selected MLP variants are saved separately for leakage-safe S07 calibration inside each relevant outer training fold. Five main MLP/RNN final-member weights per protocol/lead are retained for existing downstream diagnostics; all per-fit predictions/histories remain reproducible from verified caches.
- B warm-up and any A purges remain absent OOF keys. All required model/lead populations are checked against the frozen manifests. Amount/class scores, event metrics, rainfall ratios, original day/week paired bootstrap, station/season/telemetry slices, seed spread, learning histories and probability reliability remain inspectable. Undefined metrics retain NaN and reasons.
- A gap0 wins validation; this does not demonstrate temporal independence. A/B holdouts overlap; historical B/C test exposure and retrospective all-period station selection remain limitations. S06 never changes these facts.

## Read-only monitoring (a second terminal)

Run once in the repository directory:

```powershell
$r = '.\reports\revised\20261215_final'
Get-Content "$r\runner_state.json" -Raw
Get-Content "$r\S06_execution.log" -Tail 15
if (Test-Path "$r\point_progress.jsonl") {
    Get-Content "$r\point_progress.jsonl" -Tail 5 | ForEach-Object { $_ | ConvertFrom-Json } |
        Select-Object recorded_utc, phase, completed, total, config_id, family, lead, fold, reused
}
```

`completed/total` refers to the current job batch; sensitivity has three 15-job batches. Progress includes reused fits, so it differs from new-fit counts. To count distinct completed jobs across restarts:

```powershell
Get-Content "$r\point_progress.jsonl" | ForEach-Object { $_ | ConvertFrom-Json } |
    Sort-Object cache_id -Unique | Group-Object phase | Select-Object Name, Count
```

At full completion this contains tuning2160, sensitivity45, oof990 and final990. Caches are committed before progress events, so an interrupted job may already be reusable even if its final event was not written. Detailed worker output is retained in `S06_worker_<PID>.log`.

Inspect processes and recorded failures without stopping anything:

```powershell
Get-CimInstance Win32_Process |
    Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'run_final\.py|spawn_main' } |
    Select-Object ProcessId, ParentProcessId, CommandLine
if (Test-Path "$r\fit_failures.jsonl") { Get-Content "$r\fit_failures.jsonl" -Tail 3 }
Get-Content "$r\runner_state.json" -Raw
```

Other applications can also have Python multiprocessing workers; compare parent/PIDs with the runner state and worker log filenames. A traceback, `state: failed`, or nonzero terminal exit requires inspection. Retained old failure logs are historical evidence, not proof that the current attempt failed.

Check completion:

```powershell
$s = Get-Content "$r\runner_state.json" -Raw | ConvertFrom-Json
[pscustomobject]@{
    State = $s.state
    Through = $s.through
    ScientificCheckpoint = Test-Path "$r\S06_verified.json"
    ExecutedNotebooks = Test-Path "$r\S06_notebooks.json"
}
```

Completion requires `State=complete`, `Through=S06`, both markers, and terminal exit0. Marker presence alone is insufficient. The next AI turn verifies hashes, populations, model records and notebook outputs before accepting S06 and creating the completed scientific slice commit.

For a read-only scientific artifact hash check (no training):

```powershell
$m = Get-Content "$r\S06_verified.json" -Raw | ConvertFrom-Json
$m.artifacts.PSObject.Properties | ForEach-Object {
    [pscustomobject]@{ Path = $_.Name; Matches = ((Get-FileHash -LiteralPath $_.Name -Algorithm SHA256).Hash -eq $_.Value) }
}
```

## Interruption and restart

Press Ctrl+C once in the training terminal and allow the runner/workers to exit. Successfully completed cache pairs are retained; only an interrupted, uncommitted fit needs repeating. Run the exact same command to resume. Never delete caches or selection freezes to force progress.

OS byte locks prevent duplicate parents and reserve two worker slots. A stale `runner.lock` file is harmless once every owner exits. If a parent was forcibly killed but a worker survived, its lock blocks a new runner until it exits; deleting the lock file is unsafe and is not recovery. Inspect processes first. Cached metadata, predictions, masks, seeds, environment, code and optional weights are hash-checked. Corruption or incompatible freezes fail with a nonzero exit rather than silently overwrite results or retune after test access.

If computation completed but notebook presentation failed, the same command reuses `S06_verified.json` and all compatible caches/artifacts, then retries presentation. If only a partial S06 attempt exists, per-fit caches are reused and validation decisions must reproduce the existing freeze exactly. Persistent progress is append-only; do not interpret duplicate restart events as new experiments.

When done, return with the runner exit code and completion state. The next work is S06 acceptance/Git checkpoint, then S07 implementation and its independent execution command. S07–S09, the final technical handover and branch/PR delivery remain pending.
