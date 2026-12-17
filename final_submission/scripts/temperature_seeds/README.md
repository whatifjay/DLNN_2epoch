# Temperature inputs and seed stability

A supplementary experiment that is not part of the submitted models. It asks two questions:

1. Does adding the ECMWF forecast temperature help? The two added inputs are the lead-k daily mean temperature and the daily maximum minus the mean.
2. Do the results hold across random seeds? Each configuration uses 5 seeds instead of 1.

The scripts reuse the submission's code in `src/dlnn` without changing it. They also use its data, date splits, architectures, training settings, inner-stopping probe and final-fit policy. Only the inputs and the seed vary. Seed `s` is the submission's seed plus `10000 × s`, so seed 0 is the submitted seed.

## Steps

Run the steps in this order from the `final_submission` folder, with the project's Python environment. Every step writes to `outputs/temperature_seeds/`.

| Step | Command | What it does | Time (Apple M5, 5 workers) |
|---|---|---|---|
| 1 | `python scripts/temperature_seeds/tempexp.py outputs/temperature_seeds 5` | Writes the keep/drop rule to `decision_rule.json` before any fit runs. Then runs 2,100 validation fits: A/B/C × MLP/SimpleRNN × with and without temperature × 5 seeds × 7 leads × 5 folds. | 26 min |
| 2 | `python scripts/temperature_seeds/analyse.py outputs/temperature_seeds` | Applies the rule to the validation predictions and writes the seed-stability tables. | seconds |
| 3 | `python scripts/temperature_seeds/testyear.py outputs/temperature_seeds 5` | Scores the test year once: 315 final fits of MLP rain-only, MLP + temperature and SimpleRNN rain-only, × 5 seeds. | 1.5 min |
| 4 | `python scripts/temperature_seeds/analyse_test.py outputs/temperature_seeds` | Computes the paired test-year differences and counts the seeds each configuration wins. | seconds |

Step 1 refuses to overwrite an existing output folder. Pass a new folder name to repeat the experiment.

## Decision rule

The rule was fixed before the first fit. Temperature is kept for a protocol and model family only if all three conditions hold on the validation predictions, averaged over the 5 seeds:

1. Validation MAE is lower beyond chance at one lead or more. The 95% interval, from resampling calendar weeks, must lie entirely below 0.
2. No lead gets worse beyond chance.
3. Mean MAE over leads 1–7 is lower, and mean RMSE is not higher.

## Results

Recorded on 17 December 2026.

- **Validation:** temperature passed the rule only for the MLP on split B. The mean MAE change was −0.010 mm/day, with all 7 leads improving and lead 6 improving beyond chance. It did not pass for A or C (−0.002 and −0.003 mm/day), or for the SimpleRNN in any split.
- **Test year, scored once:** temperature lowered MLP test MAE by 0.008, 0.009 and 0.010 mm/day in A, B and C, about 0.7–0.8%. The gain was beyond chance at lead 1 in all three splits.
- **Seed stability:** on the test year, the rain-only MLP beat the SimpleRNN in 4–5 of 5 seeds at every lead in every split. In the 5-seed averages the SimpleRNN was worse in all 21 split × lead cases, 9 of them beyond chance. Validation on split B was mixed because its validation sample is small (1,901 station-days).
- **Reproduction check:** the seed-0 rain-only runs reproduced all 42 submitted final epoch counts. Their test MAE matched the submitted figures to 3 decimals. Single predictions differ by up to 0.14 mm/day from the archive because training on Apple Silicon differs slightly from the Intel machine that produced the archive.
