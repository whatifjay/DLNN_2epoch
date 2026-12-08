# Open-Meteo acquisition

Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the latest user decisions alongside [open_meteo_extraction_plan_v2.md](open_meteo_extraction_plan_v2.md). This implementation gathers forecast and historical gridded model data and validates their structure and completeness. Comparison against SNIRH, forecast accuracy assessment, modelling and feature engineering are outside this workload. Production is currently approved for `ecmwf_ifs025` only. Other forecast products and historical extraction remain disabled until separately approved and added to their corresponding configuration lists.

The configured period is 2024-01-01 through 2026-09-30 in GMT: 1,004 days and 24,096 expected hours per location/product. Only `precipitation` and `temperature_2m` are enabled. Forecast horizons depend on the product, as listed below; historical requests use the two base variables without lead suffixes. SNIRH station data are the historical observations; Open-Meteo historical products and day 0 are model output.

The user confirmed that SNIRH uses fixed GMT+0/UTC. No Portugal daylight-saving conversion is applied. Whether SNIRH measurements are instantaneous or hourly averages will be confirmed later and does not block gathering.

The user prioritises **six distinct viable forecast families** and permits different horizons by product. The original period is retained, overall completeness stays at **95%**, and the yearly threshold is **89%**, a one-percentage-point relaxation from 90% that allows IFS 0.25° to retain day 7. Category allocation is flexible. **All six products below passed the full-period pilot at Évora and three catalogue stations**, using their configured horizons and explicit catalogue altitudes. This establishes pilot availability, not coverage at all 96 stations or production approval. The candidate list may contain more than six documented products supported by the script; the approved selection is capped at six distinct families. Aliases and discontinued legacy products cannot fill slots.

| Forecast product | Family | Requested leads | Requested weather fields |
| --- | --- | --- | ---: |
| `jma_gsm` | JMA GSM | 0-7 | 16 |
| `cmc_gem_gdps` | GEM | 0-7 | 16 |
| `ncep_gfs_seamless` | GFS | 0-7 | 16 |
| `ecmwf_ifs025` | IFS | 0-7 | 16 |
| `icon_global` | ICON | 0-6 | 14 |
| `meteofrance_arpege_world` | ARPEGE | 0-3 | 8 |

`lead_days` supplies the default 0-7 range; `model_lead_days` overrides ICON and ARPEGE. A shorter-horizon product is assessed only on its configured leads; unsupported extra leads are not added as mandatory null columns. Day 0 is supplementary, and every configured positive lead must pass both completeness thresholds.

Earlier diagnostic checkpoints may retain additional columns from wider requests. Those preserved columns do not expand the configured eligibility range or trigger another download.

A model's physical forecast length is different from the offsets retained by Previous Runs. ICON forecasts can extend to 180 hours and ARPEGE to 102/114 hours, but current Previous Runs storage retains days 1-6 and 1-3 respectively; the city API probes confirmed the next offset is absent. Some other products forecast up to 15 or 16 days, which does not establish that those horizons are archived or available through this endpoint. Extended Single Runs gathering remains disabled and requires separate testing and approval. See [replacement research](reports/replacement_model_research.md) for sources.

For catalogue stations, every forecast and historical request sends the supplied station altitude explicitly as `elevation`, using land-cell selection. Metadata retains station coordinates/altitude, requested elevation, returned coordinates/elevation and exact product identity. Évora city is a separate acceptance/pilot point without a supplied station altitude and uses the API's terrain elevation.

## Python and dependencies

The project runs on **macOS, Linux and Windows**. You need Python 3.9 or newer with the packages in `requirements.txt` (`requests>=2.24`, `pandas>=1.5`). The extractor never installs packages or changes your Python environment, so set one up first. Always run commands from the project folder (the one containing `extract_open_meteo.py`), in a terminal you can leave open during long downloads.

### macOS / Linux (Terminal, zsh or bash)

```bash
cd path/to/DLNN_2epoch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, use `python3` to create the environment: the system may not have a `python` command. Once `.venv` is activated, `python` points to the environment, so the commands below work unchanged. Run `source .venv/bin/activate` again in each new terminal. To stop the Mac sleeping during an unattended extraction, prefix the command with `caffeinate -i`, for example `caffeinate -i python extract_open_meteo.py extract --models ecmwf_ifs025`.

### Windows (PowerShell, e.g. in VS Code)

```powershell
cd path\to\DLNN_2epoch
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts for your user once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Use `py` if `python` is not on your PATH. In Command Prompt instead of PowerShell, activate with `.venv\Scripts\activate.bat`.

#### Optional Windows fallback: QGIS's bundled Python

On the original Windows machine, no standalone Python was available, and the Python bundled with QGIS 3.28.8 was used instead (`C:\Program Files\QGIS 3.28.8\apps\Python39\python.exe`, with requests 2.24.0 and pandas 2.0.2). It needs the QGIS `bin` DLL directory registered inside its Python process for SSL. The following wrapper applies only to the current invocation; it does not edit PATH, install packages, change certificate verification or modify QGIS. Adjust the path to your QGIS version:

```powershell
$qgisPython = 'C:\Program Files\QGIS 3.28.8\apps\Python39\python.exe'

function Invoke-OpenMeteo {
    param([string[]]$ExtractorArgs = @('dry-run'))
    & $qgisPython -c "import os, runpy, sys; qgis_dlls = os.add_dll_directory(r'C:\Program Files\QGIS 3.28.8\bin'); sys.argv = ['extract_open_meteo.py'] + sys.argv[1:]; runpy.run_path('extract_open_meteo.py', run_name='__main__')" @ExtractorArgs
}
```

With this fallback, replace `python extract_open_meteo.py ...` in the commands below with `Invoke-OpenMeteo -ExtractorArgs @('command', 'argument', ...)`. For example:

```powershell
Invoke-OpenMeteo -ExtractorArgs @('dry-run')
Invoke-OpenMeteo -ExtractorArgs @('extract', '--models', 'ecmwf_ifs025', '--quota-mode', 'server')
```

To run the offline tests with it:

```powershell
& $qgisPython -c "import os, runpy, sys; qgis_dlls = os.add_dll_directory(r'C:\Program Files\QGIS 3.28.8\bin'); sys.argv = ['unittest', '-v', 'test_open_meteo']; runpy.run_module('unittest', run_name='__main__')"
```

### Running the commands

The commands in the rest of this README are identical on every platform once the environment is activated. They are written as `python ...`; if you skipped the virtual environment, use `python3` on macOS/Linux or `py` on Windows. Folder paths are shown with `/`; Windows accepts either `/` or `\`.

## Offline checks

These commands make zero weather API requests:

```shell
python extract_open_meteo.py dry-run
python -m unittest -v test_open_meteo
```

Running `python extract_open_meteo.py` without a command also performs a dry run. It prints the enabled fields, catalogue size, selected pilot stations and estimated quota consumption.

Note: `test_open_meteo.py` is not currently committed to this repository, so the `unittest` command fails until it is added back.

The offline suite uses synthetic responses and temporary files to check request toggles, schema and units, expected timestamps, coverage rules, retry accounting, preservation of existing columns and independent restart/resume behavior. Passing it does not establish live archive availability.

## Bounded live tests

The acceptance command requests Évora city at latitude 38.572157, longitude -7.908406, on 2026-05-01, using `ecmwf_ifs`, GMT and both variables at leads 0-7:

```shell
python extract_open_meteo.py acceptance
```

Expected structure is 24 rows and 17 CSV columns, including `timestamp_utc`. `Test_Évora.csv` is used only to check the weather-field schema; its dates, returned coordinates and unknown model prevent numerical reference comparison. The command saves raw JSON, CSV, URL/status, returned coordinates/elevation, units and missing-value checks under `tests/output/evora_acceptance*`. A null fails strict acceptance; inspect the saved metadata and report it.

Run full-period forecast screening for all configured candidates or a named subset:

```shell
python extract_open_meteo.py test
python extract_open_meteo.py test --models ecmwf_ifs025,icon_global
python extract_open_meteo.py test --models meteofrance_arpege_world
```

Each product is first tested over the full period at Évora city. If it passes the completeness thresholds, the test continues at three catalogue stations: the northernmost, westernmost/coastal and southernmost locations. A failed city screen stops additional station requests for that product and records the failure. Unexpected API or parsing errors stop the test with coverage recorded as unknown. This is a bounded pilot, covering at most four locations per product, not all 96 catalogue stations. Repeat the command to reuse verified checkpoints and continue independent products.

Test historical support separately, over the same full period and pilot locations:

```shell
python extract_open_meteo.py historical-test
python extract_open_meteo.py historical-test --models era5,ecmwf_ifs
```

This uses `era5` and `ecmwf_ifs` on the Historical Weather archive endpoint, with precipitation and temperature and no forecast-lead suffixes. It screens the city before continuing to the three catalogue stations. These are two historical gridded model products, separate from the forecast-family selection and from SNIRH observations. Historical production remains blocked by the empty `historical_models` list. Extended leads and Single Runs extraction remain disabled.

The altitude-aware pilots use `tests/output/station_altitude/forecast/<model>/` and `tests/output/station_altitude/historical/<model>/`. Original default-elevation pilot outputs remain in `tests/output/full_period/`; they are retained as evidence rather than overwritten. Catalogue downloads made without explicit station altitude cannot be reused under the new policy. City downloads using the same API terrain-elevation settings may be reused after identity, query and checksum validation. Prior acceptance and sequential/three-concurrent request evidence remains under `tests/output/` and is discussed in the validation report; `test` and `historical-test` now run the full-period coverage pilots only.

## Review and approval

Read these files before approving bulk work:

- [reports/validation_report.md](reports/validation_report.md): actual results, failures, timings, consumption and the recommended eligible selection.
- [reports/model_comparison.csv](reports/model_comparison.csv): current coverage aggregates by product, variable and configured lead.
- `reports/api_availability.csv`: one row per product/location/field/lead, including valid/null/invalid counts, yearly coverage and longest missing runs.
- `reports/model_selection.json`: completed pilot eligibility and recommended products, when the pilot finishes.
- `reports/historical_availability.csv` and `reports/historical_selection.json`: independent historical-product coverage and selection.
- [reports/model_documentation.md](reports/model_documentation.md): product identity, composite constituents/overlap, source documentation and limitations.
- [reports/replacement_model_research.md](reports/replacement_model_research.md): replacement search and source-backed reasons for exclusions.
- [reports/station_reconciliation.csv](reports/station_reconciliation.csv): the 96 target codes against 102 codes in existing SNIRH exports.
- `tests/output/`: raw responses, request metadata, acceptance checks, concurrency comparisons and restart evidence.

Every enabled variable at every configured positive lead for that product must meet at least **95% overall coverage and 89% in each requested year segment** at every pilot location. The 2026 segment ends on September 30. Day 0 is reported separately. Missing timestamps and absent requested fields count as missing, and a failed request means unknown coverage. Negative precipitation-family values are retained as supplied in full-period CSV/raw data, flagged and excluded from valid coverage; they are not clipped to zero. Strict short acceptance checks reject negative precipitation. Zero precipitation is valid.

Historical products must meet the same completeness thresholds for each enabled base variable at every pilot location, without forecast leads.

Geography/resolution do not establish forecast accuracy. A seamless product remains a composite and is not independent evidence of its component models. Detailed findings belong in the completed test report; the configured candidate list is not an approved production selection.

After explicit approval, populate `config.json`'s `models` list with the approved forecast IDs that passed the pilot, and `historical_models` with the approved archive IDs. Keep at most six distinct forecast families and at most two historical products. Experimental legacy AIFS and legacy IFS 0.4° are excluded; an accepted API ID does not demonstrate an active product. The extractor additionally checks the corresponding completed pilot, tested period, enabled fields, altitude policy and coverage thresholds before production. A successful pilot alone does not grant approval.

## Production and independent resumption

The current approved product can be started or resumed with:

```shell
python extract_open_meteo.py extract --models ecmwf_ifs025
```

Repeating the command resumes its verified checkpoints. To gather useful remaining data while observing server limits instead of waiting for the local estimated budgets, use:

```shell
python extract_open_meteo.py extract --models ecmwf_ifs025 --quota-mode server
```

This diagnostic mode uses one worker and ordinary extraction requests; it does not send dummy requests or redownload completed data to find a limit. It still honours server quota/reset information and HTTP 429 cooldowns. See the quota section below before choosing the mode. Changing quota mode does not change the requested dataset or checkpoint identity.

These additional examples require the relevant products to be approved and added to their configuration lists first:

```shell
# All approved products, all 96 configured catalogue stations.
python extract_open_meteo.py extract

# Any approved subset; no other model outputs are processed.
python extract_open_meteo.py extract --models jma_gsm,ncep_gfs_seamless

# Historical products have their own approved list and independent checkpoints.
python extract_open_meteo.py extract-historical
python extract_open_meteo.py extract-historical --models era5
python extract_open_meteo.py extract-historical --models era5,ecmwf_ifs
```

Forecast products use `data/open_meteo/forecast/<model>/<uid>.csv`; historical products use `data/open_meteo/historical/<model>/<uid>.csv`. Every product has its own metadata sidecar, raw-response directory and completion state. CSV files have one row per expected UTC hour and exact API field names. The original station code remains in metadata; numeric UID filenames avoid slash collisions. Forecast and historical `ecmwf_ifs` outputs use different endpoints and directories and retain those identities.

Saved identity, coordinates, endpoint, elevation/spatial settings, timestamps, units and content hash are checked before reuse. Completed requests containing genuine archive nulls are checkpoints, so restarting does not repeatedly download the same missing archive values. Newly enabled fields download only previously unrequested fields/intervals and join on the exact timestamp. Existing values and disabled columns are preserved. Changed variables or altitude settings require a fresh pilot before production. Valid matching pilot station downloads can be reused in production. Repeating either extraction command with a single product resumes that product without processing the others.

New raw responses also receive a `raw/*.request.json` sidecar containing the query, endpoint and raw-file SHA-256 checksum before the CSV checkpoint is committed. If interrupted after both raw files are saved, the next run verifies and reuses that response without another API request. Older raw responses without this proof remain preserved; the extractor does not infer their query or overwrite them. Existing valid CSV/metadata checkpoints remain reusable. Responses not yet persisted with their proof may need to be requested again.

Ctrl+C cancels queued stations and wakes workers waiting for quota, keeping completed chunks, metadata and usage accounting. The main thread checks worker completion every 0.5 seconds so the interruption is handled promptly on every platform (this matters most on Windows). An HTTP request already in progress may still need to finish or time out before shutdown completes. Repeat the relevant model/subset command to resume. A process lock prevents two extractors using this workspace ledger simultaneously. Keep the terminal open, the computer awake, and the network connected during unattended work. On macOS, `caffeinate -i` (see above) keeps the computer awake; on Windows, adjust the power and sleep settings.

## Quota accounting and operation

The default `--quota-mode local` uses 1-3 workers sharing conservative budgets of 480 equivalent calls/minute, 4,000/hour, 8,000/day and 240,000 per rolling 31 days. These budgets may be lowered. The limiter reserves estimated weighted cost before every attempt, including retries, and retains the ledger across restarts. It waits automatically when a local budget or a server cooldown is active. The interactive terminal displays one quota/cooldown line and refreshes it every ten seconds, including the reason and remaining wait, instead of appending repeated messages. Ctrl+C still interrupts waits.

The corrected reservation is `ceil(max(1, (fields / 10) * max(1, days / 14)))` for one location/product. Each variable at each requested forecast lead counts as a field. For the configured 1,004 days:

| Request | Public-source fractional weight | Conservative reservation |
| --- | ---: | ---: |
| 16-field forecast, including IFS | 114.743 | 115 |
| ICON, 14 fields | 100.400 | 101 |
| ARPEGE, 8 fields | 57.371 | 58 |
| Historical product, 2 fields | 14.343 | 15 |

The previous formula applied a minimum to `fields / 10` before multiplying by days, so it reserved 72 for both ARPEGE and historical requests. That overestimated those requests; older totals in validation reports describe that earlier accounting and are not current download estimates. Existing ledger entries are retained rather than retroactively reduced without server evidence. The IFS estimate remains 115. Splitting requests does not remove the weighted data cost and rounding can increase the local reservation. See the [public server weighting implementation](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Helper/Writer/ForecastApiResult.swift) and [Open-Meteo pricing](https://open-meteo.com/en/pricing).

With `--quota-mode server`, the extractor skips the configured local estimated caps and forces one worker. It records server responses during the remaining approved extraction. This can encounter HTTP 429; it honours `Retry-After` and valid server rate-limit/reset information, shares and persists cooldowns, and uses bounded retries. Repeated HTTP 429 responses stop dispatch after the retry limit. Server mode does not bypass approval, the process lock, checkpoint checks or server cooldowns. Returning to local mode uses the same preserved usage ledger. Both modes wait for a supplied server reset when the reported remaining allowance cannot cover the next request.

Both modes record `quota_mode`, `server_equivalent_calls` and `rate_limit_headers` in `logs/api_requests.jsonl`. Captured headers include `X-RateLimit-Cost`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, `X-RateLimit-Window` and `Retry-After` when supplied. A valid server-reported cost reconciles that attempt's reservation; absent or invalid cost headers leave the estimate in place. These records allow comparison between predicted and reported costs and the observed limit/reset behaviour without discarding existing outputs. Existing station metadata is not rewritten merely to add logging; new requests retain their own response details.

`logs/api_usage.json` holds persistent usage. `logs/api_pause.json` separately holds the server cooldown and the latest supplied server quota/reset snapshot, preserving these across restarts. These files are a record of this extractor's requests; they do not establish a complete provider counter or discover other tools, computers or processes sharing the access IP. Add known external consumption to `known_external_usage` as objects containing a numeric UTC Unix timestamp in seconds and a numeric equivalent-call cost. For example, the following entry represents 250 equivalent calls at 2026-11-29 10:00 UTC; use the actual external request time and cost:

```json
"known_external_usage": [
  {"timestamp": 1795946400.0, "cost": 250}
]
```

Keep the ledger, pause state, request log, CSVs, metadata and raw-response directories together. Restarting or changing quota mode verifies and reuses completed downloads; only outstanding fields/date chunks require requests. A request interrupted before its raw response and proof are saved may need to be repeated. Retries are bounded; invalid non-transient 4xx parameters stop. Long failed requests can fall back to smaller non-overlapping date chunks. Response metadata records wall-clock elapsed time and bytes; it also retains Open-Meteo's `generationtime_ms` in raw JSON, which measures a different thing.

## Cleaning the ECMWF data

`clean_ecmwf.py` turns the downloaded `ecmwf_ifs025` checkpoints into analysis-ready files without touching the originals. Run it from the project folder on any platform, with no API requests:

```shell
python clean_ecmwf.py
```

It writes `data/clean/ecmwf_ifs025/<uid>.csv` (one file per station, same layout as the source), `data/clean/ecmwf_ifs025_all_stations.csv.gz` (all 96 stations in one long table with `station_uid`, `station_code`, `station_name`, `latitude`, `longitude`, `altitude_m`; pandas reads the `.gz` directly) and `data/clean/ecmwf_ifs025_cleaning_report.json` (hours filled and still blank per station and column).

Rules: the full 2024-01-01 to 2026-09-30 period is kept. The archive starts at 2024-02-02 22:00 and each lead starts one day later, so those early hours stay blank. Interior gaps at leads ≥ 1 are filled with the mean of the neighbouring leads (k−1 and k+1, never lead 0), rounded to 0.1, and marked in a `<column>_filled` flag column. In practice this fills lead-5 and lead-7 precipitation for 129 hours from 2026-04-17 13:00. Day-0 precipitation's 243-hour gap from 2024-02-19 22:00 stays blank, because lead 1 is a different forecast run. Nothing is clipped, dropped or interpolated in time.

## Inputs and remaining scope

`stations_meteorologica_in_use.csv` is the verified supplied source of 96 station identities/coordinates: 92 active, two suspended and two deactivated. `active_only` defaults to false. The plan's `alentejo_station_coordinates_all.csv` was absent at inspection, so its existing source was reused without changing either catalogue. The six additional downloaded SNIRH station codes have supplied coordinates in `stations_meteorologica.csv`, documented separately; they were not added to the extraction target. Only 13 of the 96 target locations have hourly air-temperature headers, and header presence alone does not demonstrate observations.

`Master Reference Index.txt`, project `AGENTS.md` and the plan's Berlin example `open-meteo-52.51N13.42E38m.csv` were absent at initial inspection. No content from those files was assumed. `PROJECT_CONTEXT.md` now records the user's subsequent decisions. Preserve provider and Open-Meteo attribution, including any product-specific licence requirements documented in the model report.

Production is approved for `ecmwf_ifs025` only; the user starts it from their terminal. Other products remain unapproved. A completed dataset can only be claimed after extraction and review of `reports/data_quality.csv` for forecasts and `reports/historical_data_quality.csv` for historical products at every production station/product.
