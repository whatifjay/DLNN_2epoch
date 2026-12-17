# AgroRain

[**AgroRain_B.ipynb**](AgroRain_B.ipynb) is the final notebook for the agricultural backtest. The primary model is the temperature-and-wind MLP ensemble trained under protocol B, with SimpleRNN and statistical benchmarks. The [A/B/C development comparison](AgroRain.ipynb) gives the full split, input-selection and robustness evidence. B uses expanding-window validation because future observations cannot inform earlier forecast updates. B and C have very similar errors on their shared test set.

## Run the final notebook

From this directory, use Python 3.12 and the packages in [requirements.txt](requirements.txt).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab AgroRain_B.ipynb
```

On macOS or Linux, use `python3.12` to create the environment and `.venv/bin/python` to launch it. Select the matching Python kernel and choose **Restart Kernel and Run All Cells**. Leave all four switches `False` for the default offline run, verified in 108 seconds on Windows.

The default evaluates 14 B ensembles across the two architectures and seven leads, with 70 saved members. `TRAIN_FINAL_MODELS` refits those 70 members and writes new weights to `outputs/`. `REBUILD_DATASET` checks the local rain, temperature and wind data pipeline. `RUN_INPUT_SELECTION` and `RUN_ROBUSTNESS_EXPERIMENTS` repeat the historical tests for B and can take several hours. Future final fits use B. The comparison notebook can reproduce earlier A/B/C experiments when explicitly enabled.

## Dataset and provenance

The supplied data contain the original SNIRH station exports used to assess gauge coverage and the original Open-Meteo ECMWF IFS 0.25° station CSVs and request metadata for the final gauges. The audit calendar is 3 February 2024 to 29 September 2026 in UTC. The final model population has 8,339 station-days across nine gauges and eight grid cells. The data directory also contains the final model table, the full daily audit table, frozen date assignments, quality flags and the retained original validation forecasts.

- Gauges and forecasts. [SNIRH](https://snirh.apambiente.pt/) · [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api).
- Dataset copies. [Bundled dataset](data/) · [Pinned repository dataset](https://github.com/whatifjay/DLNN_2epoch/tree/6420ec499a52b7326dd3234595d7636cab9165d1/final_submission/data). The repository link requires access.
- Source records. [Provenance and checksums](evidence/provenance.json) link the included historical results to their original artifacts. [Original forecast extractor](extract_open_meteo.py) and [original SNIRH downloader](scripts/download_snirh.py) document collection; the [wind downloader](scripts/download_open_meteo_wind.py) repeats the original forecast requests for 10 m wind speed. The optional rebuild reads the local archives. The scripts make network requests only when manually invoked in acquisition mode.

For Moodle, include the source code, an evaluator-accessible link to the dataset and the separately prepared report in the group-number ZIP or RAR. The assignment limits the report to five pages in Arial 11.