# AgroRain — Orchestrator Recovery and Execution Strategy Amendment

The previous orchestration session was interrupted by the Codex five-hour usage limit. Resume the approved master implementation plan without restarting completed work.

## 1. Authoritative context

Read the following documents in full:

- `AgroRain_Master_Implementation_Plan.md`
- `IMPLEMENTATION_STATUS.md`
- `reports/revised/20261215_final/TRAINING_CONTRACT.md`

The original master plan remains authoritative regarding scientific methodology, scope, deliverables and acceptance criteria.

This prompt amends only the orchestration and computational execution strategy.

## 2. Recovered execution state

Following the interruption, I manually inspected the local processes, execution logs, orchestrator source code and verification checkpoint.

The following has been established:

- No model training workers remain active.
- S00–S04 were previously verified and committed.
- S05 completed all 540 screening fits.
- S05 started at 02:07:50 and finished at 03:48:14 UTC on 15 December 2026.
- `S05_verified.json` exists and contains the stage fingerprint and hashes of all seven required computational artifacts.
- Selected A configuration: `A_b03_g00`.
- Selected relative MAE: `0.821594941088479`.
- Matched validation population: 6,211 rows and 715 dates.
- Total OOF predictions: 679,374.
- Holdout scores were not accessed.
- `IMPLEMENTATION_STATUS.md` is outdated and still describes S05 as running.
- `scripts/run_final.py` already provides a standalone execution entry point.
- `src/dlnn/revision.py` currently implements S01–S05.
- S06–S08 are not yet registered in `run_stage()`.

Treat these as recovered observations and independently verify their compatibility with the current repository.

## 3. Complete S05 acceptance

Before implementing S06:

- Verify the existing S05 fingerprint and artifact hashes.
- Audit all 540 fit records and their required evidence.
- Confirm the frozen selection decision.
- Execute the required notebook and outstanding acceptance checks.
- Update the implementation status.
- Create the appropriate Git checkpoint according to the original plan.

Do not repeat compatible screening fits or regenerate verified scientific outputs unnecessarily.

## 4. Implement S06 for independent execution

Implement S06 according to the original master plan and frozen training contract.

Preserve the existing architecture and extend the current execution runner and caching mechanisms rather than creating a redundant orchestration framework.

Before launching the full computational workload:

- Implement all required S06 functionality.
- Perform appropriate unit, integration and limited smoke tests.
- Verify cache compatibility, safe restart behaviour, leakage prevention and failure handling.
- Calculate the exact number of outstanding fits by experiment family.
- Estimate computational cost using observed S05 timings and representative S06 fits.
- Preserve the approved hardware constraints unless a measured resource assessment justifies changing them.
- Update `IMPLEMENTATION_STATUS.md` with the precise execution and recovery instructions.

## 5. Separate AI orchestration from long-running computation

Do not launch the full S06 workload inside a Codex-managed execution session.

Instead, provide me with the exact PowerShell command to execute S06 independently in a normal VS Code terminal using the existing isolated Python environment.

Ensure that the standalone execution:

- Reuses verified S01–S05 artifacts.
- Runs without continuous Codex involvement.
- Writes persistent progress logs.
- Retains compatible per-fit caches.
- Supports safe interruption and restart.
- Preserves frozen methodological decisions.
- Produces the required scientific artifacts and verification checkpoint.
- Does not launch duplicate concurrent runners.

Provide additional read-only PowerShell commands for monitoring progress, detecting failures and checking completion.

Once the implementation, tests, documentation and execution commands are ready, stop the Codex turn. I will execute the full computational workload manually.

## 6. Subsequent orchestration

When I return with the completed execution results:

1. Verify and accept S06.
2. Update the implementation status and Git checkpoint.
3. Implement and test S07.
4. Provide its standalone execution command.
5. Apply the same approach to subsequent computationally expensive stages.
6. Complete S08 and S09 according to the original plan.

Do not skip, simplify or reduce the approved scientific experiments merely to conserve Codex usage.

## 7. Context and usage efficiency

Avoid repeated repository-wide audits, unnecessary progress polling, verbose intermediate narration and redundant computation.

Use the persistent implementation status, frozen contracts, verification markers, Git history and execution artifacts as the primary recovery context.

The objective is to reserve Codex usage for software engineering, scientific reasoning, debugging and acceptance, while allowing local Python processes to perform numerical computations independently.

## 8. User-approved proof-of-concept pass (subsequent instruction, 15 December 2026)

The user subsequently requested configurable controls for a proof of concept before proceeding to S07, retaining as much of the original colleague's structure as possible, with the full computation deferred until later.

This authorizes a **provisional execution profile**, not a change to the final scientific acceptance criteria. Keep the existing data, station population, features, all seven leads, A/B/C protocols, five validation folds, builders, losses, inner stopping safeguards and original notebook roles. Reuse the previously screened configurations instead of running a new hyperparameter search, and permit reduced seed-repeat/final-member budgets. Retain the original comparisons by default; expose an explicit switch to defer them for a smaller engineering pass.

Proof-of-concept predictions, selections, scores, progress and completion markers must be separated from full S06 outputs and labelled provisional. Never create or imply the full S06 acceptance checkpoint from reduced work. Compatible actual fits may be shared across profiles; preserve the interrupted full run and its completed caches. Do not select later full-run settings using proof-of-concept holdout scores, and disclose this additional test exposure.

S07 can subsequently be implemented and exercised against explicitly provisional outputs. Full S06/S07 acceptance, the full original experiment budget, final handover and Git delivery remain pending until the approved full methodology is executed and verified. Keep numerical execution independent of continuous Codex involvement; provide the terminal command after implementation/testing.

The user explicitly retains manual execution of **both full S06 and the proof of concept**. Codex prepares/verifies the implementation and commands, then stops; it must not launch either production workload.

## 9. Latest priority: provisional results and a smaller presentation notebook

The user subsequently clarified that computation is taking too long and that the immediate aim is provisional results to trim the project into a new notebook presentable to the teacher.

- The immediate deliverable no longer requires executing the original full S06/S07 budgets. Preserve those configurations and the original scientific criteria as deferred work; never imply that the full criteria were satisfied by the provisional profile.
- Reuse the independently accepted S06 predictions, scores, split/data evidence and existing comparisons. This supports a provisional presentation without additional neural training. A notebook should load saved results by default rather than fitting models during Run All.
- Quantile training, extra seeds/members, renewed hyperparameter searches and loss/learning-rate robustness sweeps are optional for this immediate presentation objective. Preserve completed/partial artifacts and distinguish incomplete studies from actual findings.
- First simplify the narrative and visible analysis around the research question, data quality, A/B/C methods, baseline versus MLP/RNN performance, selected evidence and limitations. Preserve historical notebooks, code, data and caches.
- Numerical execution remains user-only. The user's active S07 run was observed on15December2026; this clarification does not mean Codex stopped that process or that the remaining S07 workload is required for the presentation notebook. Do not change hashed numerical source while a run is active.

## 10. Finish planned delivery; defer notebook assembly

The user subsequently requested completion of the remaining planned work, then explicitly instructed: **"Don't assemble the notebook just yet. Simply finish the work planned."**

- Complete S08 technical handover, saved-result exports, reproducibility/data-access documentation and relevant checks; complete S09 dedicated-branch delivery and PR where authorized.
- Do not create or assemble the proposed new presentation notebook. Preserve all existing notebooks and their accepted executions.
- Reuse accepted provisional S06/S07 outputs. No additional training, experimental reruns or full-budget computation is required or authorized for this delivery. Exclude real-fit unit cases from the new regression pass and retain the prior full-suite evidence with this limitation stated.
- Keep full scientific acceptance pending and full budgets deferred. Academic report, group-named packaging, evaluator access and submission remain team actions.
