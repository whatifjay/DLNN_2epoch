# AgroRain

Open [AgroRain.ipynb](AgroRain.ipynb) to read the investigation with its figures and tables. [AgroRain_B.ipynb](AgroRain_B.ipynb) is a shorter version with the same sections and code, limited to the chronological split B; it uses the same saved models and runs the same switches for split B only. It compares MLP and SimpleRNN rainfall corrections for seven ECMWF lead times at nine SNIRH gauges in Alentejo. Both networks use the forecast rain features plus the same run's forecast temperature and wind speed. Each of the 42 final models is a five-member ensemble (210 saved members). Architectures and splits come from the completed reduced-budget run with rain-only inputs. Protocol C preserves the original month folds and uses the revised data and shared refit policy.

## Run the notebook

Use Python 3.12. From this directory in PowerShell, create an environment for the submitted package and launch JupyterLab.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab AgroRain.ipynb
```

On macOS or Linux, use `python3.12` to create the environment and `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. From JupyterLab, select the environment's Python kernel and **Restart Kernel and Run All**. Once dependencies are installed, the default run uses only local files. The expected kernel and dependency versions are those pinned in [requirements.txt](requirements.txt).

Keep all five switches `False` to verify the archived weights and normalisation, regenerate scores from live inference and display historical tuning and robustness evidence. To save a new executed copy from the terminal, run:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute AgroRain.ipynb --output AgroRain.executed.ipynb
```

Each enabled option creates its own directory below `outputs/`.

- **`REBUILD_DATASET`** repeats QC, imputation selection and forecast alignment offline. It verifies the rebuilt audit and final CSVs against the supplied tables.
- **`TRAIN_FINAL_MODELS`** refits the 210 ensemble members using frozen hyperparameters, epoch counts, seeds and date masks. It reports the largest difference from the archived forecasts and saves the new weights separately. TensorFlow training differs slightly between processors, so a refit on another machine is expected to differ by a small amount.
- **`RUN_HYPERPARAMETER_TUNING`** repeats the 540 revised screen fits for the 16 A splits and B/C controls. The original, wider architecture grids are reported from the historical experiments.
- **`RUN_INPUT_SELECTION`** repeats the temperature and wind experiment: four input sets, five seeds, every validation fold of A, B and C (4,200 fits), then the one-time test-year MLP fits (420). It applies the pre-set rule and compares the result with the saved tables and the archived validation predictions.
- **`RUN_ROBUSTNESS_EXPERIMENTS`** repeats the MLP loss and learning-rate checks, reusing the matching fixed Huber validation predictions. These checks, like the tuning screen, use the rain-only inputs on which the architectures were selected. On slower laptops, allow an hour or more for the screen or robustness switch, and much longer for input selection. Their results are descriptive and the fitted selection remains frozen.

The final models were built on an Apple M5 (10 cores) with Python 3.13 and TensorFlow 2.22.0. Measured notebook times on that machine:

| Run | Time |
|---|---|
| Default (load and check the 210 members, recompute all results) | about 21 s |
| `REBUILD_DATASET` (rain, temperature and wind tables) | 0.3 min |
| `TRAIN_FINAL_MODELS` (210 refits and inference) | 3.5 min |
| `RUN_ROBUSTNESS_EXPERIMENTS` (270 fits) | 5.6 min |
| `RUN_HYPERPARAMETER_TUNING` (540 fits) | 13.9 min |
| `RUN_INPUT_SELECTION` (4,620 fits) | about 2 h (estimated from a 220-fit slice) |

The earlier rain-only models were built on an Intel Core i7-1255U, where a final refit took about six times longer (42 refits in 4 min 24 s). On the M5, refitted members matched the archived forecasts exactly, and the tuning screen reproduced the rain-only winner, A_b03_g00. TensorFlow training is not bit-identical across processors: the robustness rerun on the M5 differed from the Intel archive by at most 0.004 in the summary criterion, with the same conclusions. A refit on another machine should be expected to differ by a small amount.

## Dataset and provenance

The supplied data contain the original SNIRH station exports used to assess gauge coverage and the original Open-Meteo ECMWF IFS 0.25° station CSVs and request metadata for the final gauges. The audit calendar is 3 February 2024 to 29 September 2026 in UTC. The final model population has 8,339 station-days across nine gauges and eight grid cells. The data directory also contains the final model table, the full daily audit table, frozen date assignments, quality flags and the retained original validation forecasts.

- Gauges and forecasts. [SNIRH](https://snirh.apambiente.pt/) · [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api).
- Dataset copies. [Bundled dataset](data/) · [Pinned repository dataset](https://github.com/whatifjay/DLNN_2epoch/tree/6e63152d81f4649af8e392a5ad8e5214e270435a/data). The repository link requires access.
- Source records. [Provenance and checksums](evidence/provenance.json) link the included historical results to their original artifacts. [Original forecast extractor](extract_open_meteo.py) and [original SNIRH downloader](scripts/download_snirh.py) document collection; the [wind downloader](scripts/download_open_meteo_wind.py) repeats the original forecast requests for 10 m wind speed. The optional rebuild reads the local archives. The scripts make network requests only when manually invoked in acquisition mode.

For Moodle, include the source code, an evaluator-accessible link to the dataset and the separately prepared report in the group-number ZIP or RAR. The assignment limits the report to five pages in Arial 11.