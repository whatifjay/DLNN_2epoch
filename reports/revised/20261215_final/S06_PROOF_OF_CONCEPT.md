# S06 proof of concept

The user authorized this preliminary pass after the full-run preparation. It preserves the colleague's model/presentation structure while deferring the large architecture search and extra repeats/ensemble members. It does not satisfy full S06 scientific acceptance.

`configs/agro_rain_final.json` now selects this profile:

```json
"s06": {
  "profile": "proof_of_concept",
  "tuning": "screened",
  "point_repeats": 1,
  "final_members": 1,
  "comparison_models": true
}
```

These are S06-only controls. Keep the existing `training`, imputation, station, calendar and split settings unchanged: S01–S05 are already completed and frozen. The restored data/split configuration matches the accepted checkpoints. The user's `agro_rain_final copy.json` backup is untouched.

- `profile`: `proof_of_concept` separates provisional outputs/markers; `full` enforces the full configured budget.
- `tuning`: `screened` uses exactly the S05 MLP Huber/32/2/dropout0.2 and SimpleRNN Huber/16/dense32/dropout0 for every selected A/B/C protocol. There is no new hyperparameter search. Its90 validation fits reuse S05 caches. `original_grid` retains the36/12 setting searches.
- `point_repeats`: one main-model repeat rather than five at leads1/3/7. Original seed schedules are preserved.
- `final_members`: one fresh full-development model rather than a five-member ensemble. Inner epoch selection and full-development refit safeguards remain unchanged.
- `comparison_models`: `true` retains A4/A5 linear Huber/MSE, chosen-architecture MSE/Huber, RNN run detail, keep-zero variants, original statistical/classification references and comparison notebook sections. This is the default to retain the colleague's structure. Set `false` for a smaller pass with the main MLP/RNN, their derived keep-zero output and the original statistical references; omitted comparisons are explicitly recorded as deferred.

Both profiles keep all three protocols, all seven leads, all five OOF folds, the approved train-only extreme comparison, unchanged training epochs/patience/optimizer, train-only normalization, no-temperature/no-observed-lag inputs and validation-only selection before test inference.

## Run

From a normal VS Code PowerShell terminal:

```powershell
Set-Location -LiteralPath 'C:\Workstation\EDSA\Deep Learning Neural Network\Projecto_2\DLNN_2epoch'
& .\.venv\Scripts\python.exe -u .\scripts\run_final.py --config .\configs\agro_rain_final.json --through S06
$LASTEXITCODE
```

The initial default budget is **801 new neural jobs /1,476 model.fit calls**:45 sensitivity jobs,630 selected OOF probe/refits and126 one-member full-development refits. All90 fixed-setting tuning records reuse accepted S05 fits. Statistical references, bootstrap, metrics and notebook presentation add inexpensive work. Plan approximately **2–4 hours**, with substantial variation from early stopping and CPU load; this is an estimate, not a cap or actual completed runtime.

For the smaller engineering pass set only `s06.comparison_models` to `false`: **297 new neural jobs /552 model.fit calls** (45 sensitivity,210 OOF and42 final fits). Roughly one hour is a planning estimate; it can take longer. The deferred comparisons remain pending. Neither option reduces the actual dataset or validation-fold support.

Outputs and state are separate:

```text
reports/revised/20261215_final/proof_of_concept/
data/processed/revised/20261215_final/proof_of_concept/
```

Model caches remain shared in the original `reports/revised/20261215_final/fit_cache/`; the input data/split files are read in place. There is no duplicated raw data, second workflow framework or altered historical notebook. The same revised notebooks05/06/07 consume the selected profile, print its budget/provisional label and load model histories from the shared cache. The runner explicitly passes the chosen configuration to the notebook kernels, including when using the separate full configuration.

Changing a profile after producing a selection freeze in its output folder requires inspection; do not erase the freeze or change budgets during an active run. Choose `comparison_models` before launching. Resume the same configuration after interruption.

## Monitor and completion

In a second terminal at the repository root:

```powershell
$r = '.\reports\revised\20261215_final\proof_of_concept'
Get-Content "$r\runner_state.json" -Raw
Get-Content "$r\S06_execution.log" -Tail 15
if (Test-Path "$r\point_progress.jsonl") { Get-Content "$r\point_progress.jsonl" -Tail 3 }
```

Shared model failures are retained at the base run level:

```powershell
if (Test-Path '.\reports\revised\20261215_final\fit_failures.jsonl') {
    Get-Content '.\reports\revised\20261215_final\fit_failures.jsonl' -Tail 3
}
Get-CimInstance Win32_Process |
    Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'run_final\.py|spawn_main' } |
    Select-Object ProcessId, ParentProcessId, CommandLine
```

Successful provisional completion requires exit0, runner statecomplete/profileproof_of_concept/throughS06, plus these files in the provisional report directory:

```powershell
Test-Path "$r\S06_proof_of_concept.json"
Test-Path "$r\S06_notebooks.json"
```

This profile never writes the root `S06_verified.json`. It records `full_scientific_budget_completed: false`. On return the AI audits the provisional results before developing S07 against them; full scientific acceptance remains pending.

The same root OS lock protects both profiles, including surviving workers. Ctrl+C once, wait for owned workers to exit, then rerun the identical command. Verified compatible fits are reused; incomplete fits repeat. Do not delete caches, the lock file or selection freezes. Logs/failures from the interrupted full run remain preserved separately at the base run level.

## Complete the full experiment later

The full configuration has been preserved explicitly in `configs/agro_rain_full.json`, with the same accepted inputs/splits/training settings and S06 full/original-grid/5-repeats/5-members/all-comparisons controls:

```powershell
& .\.venv\Scripts\python.exe -u .\scripts\run_final.py --config .\configs\agro_rain_full.json --through S06
```

This continues the complete original budget in the base output directories. Both the original S05 fits and compatible interrupted full-run fits remain usable. Provisional selected models/members can also be reused when their actual data, masks, architecture, policy, seed, epochs, source and environment match exactly. Every final inference still requires the current unchanged selection freeze; model reuse does not bypass that gate. Cache metadata retains the creation-freeze provenance, and the final fit log records the current freeze.

The later full search selects only from validation evidence. Proof-of-concept holdout inspection adds to the already disclosed historical test exposure and must not guide retuning or be presented as a fresh independent final test. No test score is used by the selection code.
