# Wind and temperature + wind inputs

This folder holds the input experiments that led to the final models. They follow the same design as `scripts/temperature_seeds`: the same data rows, splits, architectures, training settings, stopping procedure and seeds, and the same decision rule. The rule was written to `decision_rule.json` before each run's first fit. The rain-only comparison runs come from the temperature experiment, which reproduces the submitted rain-only predictions exactly.

| Variant | Added inputs (lead-k forecast, same ECMWF run as the rain forecast) |
|---|---|
| wind | `wind_mean` (daily mean 10 m wind speed, m/s) and `wind_range` (daily maximum minus mean) |
| temperature + wind | `temp_mean`, `temp_range`, `wind_mean` and `wind_range` |

## Steps

Run the steps in this order from the `final_submission` folder:

| Step | Command | What it does | Time (Apple M5, 5 workers) |
|---|---|---|---|
| 1 | `python scripts/download_open_meteo_wind.py outputs/wind_seeds/forecast` | Downloads wind for the nine stations. It repeats each station's original rain and temperature request and changes only the variable list. | under 1 min |
| 2 | `python scripts/wind_seeds/build_wind.py outputs/wind_seeds/forecast outputs/wind_seeds/wind_daily.csv` | Builds daily wind for the model rows and checks completeness: 0 missing values on 8,339 rows at leads 1–7. | seconds |
| 3 | `python scripts/wind_seeds/windexp.py outputs/wind_seeds/experiment outputs/wind_seeds/wind_daily.csv 5` | Writes the rule, then runs 1,050 validation fits and 105 one-time test-year fits for the MLP. | 12.5 min |
| 4 | `python scripts/wind_seeds/analyse_wind.py outputs/wind_seeds/experiment outputs/temperature_seeds` | Applies the decision rule and scores the test year. | seconds |
| 5 | `python scripts/wind_seeds/combexp.py outputs/wind_seeds/combined outputs/wind_seeds/wind_daily.csv 5` | The same as step 3 for temperature + wind. | 12.3 min |
| 6 | `python scripts/wind_seeds/analyse_wind.py outputs/wind_seeds/combined outputs/temperature_seeds` | The same as step 4. | seconds |
| 7 | `python scripts/wind_seeds/summarise_test.py outputs/temperature_seeds outputs/wind_seeds` | Writes `evidence/input_selection_test.csv`. | seconds |

The combined run was set to start only if wind helped on validation. That trigger was fixed before the wind results were seen: for the MLP, wind had to pass the rule in at least one protocol, or lower mean validation MAE in all three. Wind passed the rule in C and lowered the mean in all three protocols.

`src/dlnn/weather.py` contains the same wind aggregation as `build_wind.py`. `scripts/build_final_models.py` checks that the two produce identical tables.

## Results

These are MLP results, mean MAE over leads 1–7. Validation uses predictions averaged over 5 seeds. Test is the mean over 5 seeds of single-model MAE. The same tables are in `evidence/input_selection.csv` and `evidence/input_selection_test.csv`.

| Inputs | Validation A | Validation B | Validation C | Test A | Test B | Test C | Rule (A / B / C) |
|---|---|---|---|---|---|---|---|
| rain only | 1.1723 | 1.1512 | 1.0820 | 1.0073 | 1.2965 | 1.2922 | n/a |
| + temperature | 1.1699 | 1.1409 | 1.0788 | 0.9999 | 1.2886 | 1.2829 | no / keep / no |
| + wind | 1.1645 | 1.1243 | 1.0737 | 0.9916 | 1.2856 | 1.2836 | no / no (RMSE rose) / keep |
| + temperature + wind | 1.1602 | 1.1171 | 1.0704 | 0.9814 | 1.2788 | 1.2741 | no / no (RMSE +0.0065) / keep |

For the SimpleRNN, no variant passed the rule in any protocol. The team then adopted temperature + wind for both networks in the final models (`scripts/build_final_models.py`). The test year had been scored for each MLP candidate before that decision, and the notebook states this.
