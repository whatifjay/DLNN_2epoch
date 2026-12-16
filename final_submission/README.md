# AgroRain

Open [AgroRain.ipynb](AgroRain.ipynb) to read the investigation with its figures and tables. It compares MLP and SimpleRNN rainfall corrections for seven ECMWF lead times at nine SNIRH gauges in Alentejo. The 42 original fits use the completed reduced-budget run. Protocol C preserves the original month folds and uses the revised data and shared refit policy.

## Run the notebook

Use Python 3.12. From this directory in PowerShell, create an environment for the submitted package and launch JupyterLab.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab AgroRain.ipynb
```

On macOS or Linux, use `python3.12` to create the environment and `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. From JupyterLab, select the environment's Python kernel and **Restart Kernel and Run All**. Once dependencies are installed, the default run uses only local files. The expected kernel and dependency versions are those pinned in [requirements.txt](requirements.txt).

Keep all four switches `False` to verify the archived weights and normalisation, regenerate scores from live inference and display historical tuning and robustness evidence. To save a new executed copy from the terminal, run:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute AgroRain.ipynb --output AgroRain.executed.ipynb
```

Each enabled option creates its own directory below `outputs/`.

- **`REBUILD_DATASET`** repeats QC, imputation selection and forecast alignment offline. It verifies the rebuilt audit and final CSVs against the supplied tables.
- **`TRAIN_FINAL_MODELS`** refits the 42 models using frozen hyperparameters, epoch counts, seeds and date masks. It checks the resulting predictions against the archive and saves the new weights separately.
- **`RUN_HYPERPARAMETER_TUNING`** repeats the 540 revised screen fits for the 16 A splits and B/C controls. The original, wider architecture grids are reported from the historical experiments.
- **`RUN_ROBUSTNESS_EXPERIMENTS`** repeats the MLP loss and learning-rate checks, reusing the matching fixed Huber validation predictions. Allow several CPU hours for either optional validation switch. Their results are descriptive and the fitted selection remains frozen.

The default notebook completed in about 41 s, including kernel startup, in an isolated offline copy. The two rainfall tables were reproduced from local sources in 1 min 43 s. Running all 42 final refits and their inference checks took 4 min 24 s on an Intel Core i7-1255U CPU with Python 3.12.2 and TensorFlow 2.22.0. All fitted and refitted forecasts matched the archived values exactly on this setup. TensorFlow results may vary slightly across platforms.

## Dataset and provenance

The supplied data contain the original SNIRH station exports used to assess gauge coverage and the original Open-Meteo ECMWF IFS 0.25° station CSVs and request metadata for the final gauges. The audit calendar is 3 February 2024 to 29 September 2026 in UTC. The final model population has 8,339 station-days across nine gauges and eight grid cells. The data directory also contains the final model table, the full daily audit table, frozen date assignments, quality flags and the retained original validation forecasts.

- Gauges and forecasts. [SNIRH](https://snirh.apambiente.pt/) · [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api).
- Dataset copies. [Bundled dataset](data/) · [Pinned repository dataset](https://github.com/whatifjay/DLNN_2epoch/tree/6e63152d81f4649af8e392a5ad8e5214e270435a/data). The repository link requires access.
- Source records. [Provenance and checksums](evidence/provenance.json) link the included historical results to their original artifacts. [Original forecast extractor](extract_open_meteo.py) and [original SNIRH downloader](scripts/download_snirh.py) document collection. The optional rebuild reads the local archives. The scripts make network requests only when manually invoked in acquisition mode.

For Moodle, include the source code, an evaluator-accessible link to the dataset and the separately prepared report in the group-number ZIP or RAR. The assignment limits the report to five pages in Arial 11.