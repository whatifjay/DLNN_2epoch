# AgroRain

[**AgroRain.ipynb**](AgroRain.ipynb) runs the rainfall evaluation and agricultural backtest. The submitted model is the Protocol B MLP with forecast temperature and wind. The notebook compares it with SimpleRNN and statistical benchmarks, and includes the A/B/C split, input-selection and robustness evidence.

**`AgroRain.ipynb` is the only notebook that forms part of the final submission.** The other notebooks in this folder (`AgroRain_B.ipynb` and `AgroRain_B_Observed_Wind.ipynb`) are intermediate work kept for experimental purposes. They are not part of the submitted results.

## Run the final notebook

Extract the full submission and open a terminal in the `final_submission` folder, where `AgroRain.ipynb` and `requirements.txt` are located. Keep `data/`, `evidence/`, `models/` and `src/` alongside the notebook. Create the local `.venv` on each computer and exclude it from the shared archive.

Use 64-bit [Python 3.12](https://www.python.org/downloads/) and an internet connection for the first setup. The notebook runs on CPU. The pinned TensorFlow release provides Python 3.12 packages for Windows x86-64, Linux x86-64 and ARM64 with glibc 2.27 or newer, and Apple Silicon Macs with macOS 12 or newer. Intel Macs, native Windows ARM64 Python and 32-bit Python are outside this setup. If TensorFlow reports a missing DLL on Windows, check the Visual C++ Redistributable described in the installation guide. [TensorFlow release files](https://pypi.org/project/tensorflow/2.22.0/#files) · [TensorFlow installation guide](https://www.tensorflow.org/install/pip)

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab AgroRain.ipynb
```

### macOS or Linux

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m jupyterlab AgroRain.ipynb
```

### In the notebook

Select the Python kernel from this folder’s `.venv` and choose **Restart Kernel and Run All Cells**. The first code cell checks `requirements.txt` and runs the installation in the selected kernel if any pinned version is missing or different. When all versions match, it skips the installation.

If you see `_ARRAY_API not found` while importing pandas or PyArrow, check the selected kernel. A shared Python installation can contain older compiled packages that conflict with the pinned NumPy version. Select the AgroRain virtual environment and restart the kernel.

If you already use VS Code with its Jupyter extension, you can create the Python 3.12 environment using the first command for your platform, install just the kernel with that environment’s Python using `-m pip install ipykernel==7.4.0`, then let the first notebook cell install the remaining packages. Choose **Select Kernel → Python Environments** and select this folder’s `.venv`. If an import fails immediately after installation, restart the kernel and run all cells again.

Leave all five switches `False` for the standard offline run after installation. The notebook checks the bundled files, runs the 42 saved five-member ensembles across protocols A/B/C, and regenerates the evaluation tables and plots. Allow several minutes, depending on the machine. Enable the optional switches only to rebuild the data, repeat tuning, input selection or robustness experiments, or refit the networks. These modes can take much longer and write results under `outputs/`.

## Dataset and provenance

The supplied data contain the original SNIRH station exports used to assess gauge coverage and the original Open-Meteo ECMWF IFS 0.25° station CSVs and request metadata for the final gauges. The audit calendar is 3 February 2024 to 29 September 2026 in UTC. The final model population has 8,339 station-days across nine gauges and eight grid cells. The data directory also contains the final model table, the full daily audit table, frozen date assignments, quality flags and the retained original validation forecasts.

- Gauges and forecasts. [SNIRH](https://snirh.apambiente.pt/) · [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api).
- Dataset copies. [Bundled dataset](data/) · [Pinned repository dataset](https://github.com/whatifjay/DLNN_2epoch/tree/6420ec499a52b7326dd3234595d7636cab9165d1/final_submission/data). The repository link requires access.
- Source records. [Provenance and checksums](evidence/provenance.json) link the included historical results to their original artifacts. [Original forecast extractor](extract_open_meteo.py) and [original SNIRH downloader](scripts/download_snirh.py) document collection; the [wind downloader](scripts/download_open_meteo_wind.py) repeats the original forecast requests for 10 m wind speed. The optional rebuild reads the local archives. The scripts make network requests only when manually invoked in acquisition mode.

For Moodle, include the source code, an evaluator-accessible link to the dataset and the separately prepared report in the group-number ZIP or RAR. The assignment limits the report to five pages in Arial 11.
