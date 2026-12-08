# Open-Meteo extraction — implementation plan for VS Code / Codex

**Project:** NOVA IMS — Deep Learning Neural Networks | Alentejo  
**Revision:** 2 — six-source portfolio, explicit seamless products, coverage eligibility and model-specific extraction.
**Scope:** Data acquisition and validation only. Follow Ponytail: straightforward Python, minimal dependencies, no speculative architecture.  
**Target period:** 2024-01-01 through 2026-09-30 inclusive (UTC).

## 1. Inputs and objective

Read these existing project files (locate them in the VS Code workspace; do not assume an absolute path):

- `Master Reference Index.txt`: §11–12 establish dataset acquisition, benchmarking, methodological correctness and error analysis; §5.2–5.3 cover chronological validation and leakage prevention. The final prediction target is not specified.
- `alentejo_station_coordinates_all.csv`: 96 station IDs and coordinate pairs (92 active, 2 suspended, 2 deactivated). Use all 96 for historical extraction unless explicitly filtered. Use `stations_meteorologica_in_use.csv` as original source if necessary.
- `snirh_header_station_counts.csv`: 102 stations with hourly precipitation and 19 with hourly air temperature. Reconcile the 102 vs 96 discrepancy with the actual SNIRH station IDs when available; the summary alone cannot identify unmatched stations. Do not invent coordinates or assume that temperature is observed at all locations.
- `open-meteo-52.51N13.42E38m.csv`: reference wide-format export, with 24,096 hourly timestamps and variable-specific day 0–7 columns. Day 7 temperature and precipitation each have 588 missing hours. Its model identity is unknown; do not treat it as a numerical reference for Évora.

Acquire archived forecasts at explicit fixed lead times of 24–168 hours, plus day 0 as a supplementary model reference. Keep each named model separate. SNIRH observations remain the ground truth; Open-Meteo historical data and day 0 are model-derived, not station measurements.

## 2. Data sources and selection

Primary endpoint: `https://previous-runs-api.open-meteo.com/v1/forecast`.

Select at most six distinct forecast products, targeting two per category below. These are candidates, not a confirmed selection. All must cover Alentejo and have usable precipitation and temperature at each lead from day 1 through day 7. Check the current Previous Runs documentation and live API before approval.

| Category | Initial candidate | API model ID |
|---|---|---|
| Global comparison (outside Europe) | Japan JMA GSM | `jma_gsm` |
| Global comparison (outside Europe) | Canada GEM Global | `cmc_gem_gdps` |
| Explicit seamless product | Germany DWD ICON Seamless | `icon_seamless` |
| Explicit seamless product | USA NOAA GFS Seamless | `ncep_gfs_seamless` |
| Portugal suitability candidate | ECMWF IFS HRES 9 km | `ecmwf_ifs` |
| Portugal suitability candidate | UK Met Office Global 10 km | `ukmo_global_deterministic_10km` |

Global comparison means a provider outside Europe with global coverage, not a model proven to perform worse in Portugal. For the Portugal suitability category, prioritize geographic domain, spatial resolution, seven-day horizon and archive coverage; actual forecast accuracy must be assessed against SNIRH on an appropriate validation period, not assumed from geography. Research alternatives if a candidate fails (e.g. CMA GRAPES Global for the non-European group). Keep the 2+2+2 target and avoid filling slots with unsuitable products. Report fewer than six if needed; ask for approval before altering category quotas.

Do not select discontinued models, automatic `best_match`, or redundant products that use the same underlying model family (e.g. ICON Seamless plus ICON Global, or IFS 9 km plus IFS 25 km). Explicit seamless products are now requested: retain the exact product ID, label as composite and document known constituent models and regional/lead-dependent fallbacks. Do not represent a seamless product as a single underlying model or as independent evidence of its constituents. Check whether each seamless product actually differs from its global component over Alentejo; report overlap and prefer distinct providers. Do not silently substitute another model if data are missing.

**Supporting historical weather (separate extraction, off by default):** `https://archive-api.open-meteo.com/v1/archive`. Test `era5` and `ecmwf_ifs` for temperature and precipitation; `era5_land` for temperature only if enabled. Verify model IDs and field support against the archive-specific documentation. No lead suffixes for these data. Do not use the Historical Forecast API as a substitute for fixed-lead forecasts.

**Optional days 8–15 (research only, off by default):** `https://single-runs-api.open-meteo.com/v1/forecast`. IFS 9 km archive starts 2024-03-14, documents 10-day runs and includes hindcasts; most other archives start 2026-04-02, including candidates such as GFS (up to 16 days). None is documented to cover the full required period for extended leads. If later approved, retrieve individual runs via `run=YYYY-MM-DDTHH:MM`, retain initialization and valid time, calculate actual lead hours, and distinguish hindcasts and publication delay. Do not label an interpolated or nearest run as an exact lead. No bulk Single Runs extraction in the initial implementation.

## 3. Configuration and variable toggles

Use one simple `config.json` (or an existing equivalent in the repository). Keep settings editable without changing extraction code. Suggested initial values:

```json
{
  "start_date": "2024-01-01",
  "end_date": "2026-09-30",
  "station_file": "alentejo_station_coordinates_all.csv",
  "active_only": false,
  "models": [],
  "candidate_models": {
    "global_comparison": ["jma_gsm", "cmc_gem_gdps"],
    "seamless": ["icon_seamless", "ncep_gfs_seamless"],
    "portugal_suitability": ["ecmwf_ifs", "ukmo_global_deterministic_10km"]
  },
  "min_coverage_pct": 95,
  "min_coverage_per_year_pct": 90,
  "variables": {
    "precipitation": true,
    "temperature_2m": true,
    "relative_humidity_2m": false,
    "dew_point_2m": false,
    "rain": false,
    "showers": false,
    "snowfall": false,
    "cloud_cover": false,
    "wind_speed_10m": false,
    "wind_direction_10m": false,
    "wind_gusts_10m": false,
    "shortwave_radiation": false
  },
  "lead_days": [0, 1, 2, 3, 4, 5, 6, 7],
  "timezone": "GMT",
  "max_workers": 3,
  "historical_enabled": false
}
```

The empty `models` list prevents accidental production extraction before approval. After approval, populate it with the validated product IDs (at most six); allow production runs to select any subset of these IDs, or a single product, without touching other model outputs.

Allow additional documented hourly variables to be added to the map. Construct `hourly` dynamically from enabled variables and selected leads: day 0 uses the base name; day 1–7 uses `<variable>_previous_day<N>`. Use the same selection logic for tests and production. Send comma-separated field names, one explicit model and one location per request. Request °C, mm, and m/s (for future wind variables). No disabled fields may be requested. Confirm support for each newly enabled field before bulk use; report unsupported fields explicitly.

When later enabling another variable, preserve existing data: download only missing requested fields for the corresponding model, station and date interval; validate and join on exact UTC timestamp. Do not overwrite existing columns or re-download successfully saved fields merely because the configuration changes. Turning a variable off must not delete its existing data.

## 4. Initial acceptance test — Évora city, 1 May 2026

Use a city-centre test point, not a station ID: latitude `38.572157`, longitude `-7.908406` (historic centre of Évora, Portuguese cultural heritage inventory). The station named ÉVORA-MONTE in the catalogue is a different location. Do not add the test point to the SNIRH station list.

- Model: ECMWF IFS 9 km (`ecmwf_ifs`).
- API: Previous Model Runs; `start_date=end_date=2026-05-01`; UTC/GMT.
- Variables: only `precipitation` and `temperature_2m`; day 0–7.
- Parameters: `latitude=38.572157`, `longitude=-7.908406`, `models=ecmwf_ifs`, `timezone=GMT`, `temperature_unit=celsius`, `precipitation_unit=mm`, `wind_speed_unit=ms`.
- `hourly` = `precipitation,precipitation_previous_day1,...,precipitation_previous_day7,temperature_2m,temperature_2m_previous_day1,...,temperature_2m_previous_day7` (expand all names literally; no ellipses in actual request).

Run a single request; save raw response JSON, a wide CSV and request/response metadata in `tests/output/`. Print the actual URL and status, returned coordinates/elevation, units, row/column counts, missing values per field and first/last timestamp. Expected shape: 24 rows × 17 columns (time + 16 weather fields), from 00:00 to 23:00 UTC. No duplicate or missing timestamps. Report nulls rather than filling them; a day 1–7 null is a coverage failure for this test, not permission to fabricate data. Use `Test_Évora.csv` for structural validation only: its dates (2026-11-22 to 2026-11-29) and returned coordinates differ from the requested acceptance test, and its model identity is unknown. Numerical comparison requires a new manual export with identical settings; compare by timestamp and field, not metadata row or column ordering.

Verify toggles with a one-variable request or with an offline test of the request builder, then restore both defaults. No bulk extraction yet.

## 5. Staged API checks and model eligibility

After the Évora test passes, run the following stages, stopping and reporting on unexpected API or parsing errors:

1. One sequential full-period request for Évora and the same model. Verify the 24,096-hour time axis and actual non-null coverage. Prefer one full-period request per station/model if it is reliable and fits the quota budget; fall back to smaller non-overlapping date chunks (e.g. 30 or 14 days) only as necessary.
2. Three concurrent requests for the same short test date, using three named products (IFS, GFS Seamless, JMA), with a shared rate limiter. Compare each to its own model reference, not to the other models. Then test three stations from the actual catalogue. Record status, timings, response size, retries and estimated weighted cost. Do not intentionally hit rate limits.
3. Test full-period availability with actual Previous Runs API requests for each candidate, first at Évora and then at three representative catalogue stations spanning northern, coastal and southern/inland Alentejo. Request both variables and all eight leads, not just timestamps or day 0. Check each field against the expected 24,096 UTC hours, and calculate coverage as valid numeric hours / expected hours × 100. Count absent timestamps and fields as missing; distinguish request failures (unknown coverage) from genuine archive nulls. Report first/last valid value, longest missing run, and coverage by year (2024, 2025, January–September 2026). Zero precipitation is valid. Do not fill missing values. Use actual full-period responses, not a few sampled dates, to establish eligibility. Reuse valid test downloads for production where station IDs, coordinates and settings match.
4. Produce `reports/api_availability.csv`, including model/product ID, category, station, field, lead, requested period, first/last valid timestamp, expected/valid/null counts, coverage %, yearly coverage, longest missing run, status and error. The Berlin example has 24,096 timestamps but only 23,508 valid day-7 hours (97.56%) for each core variable. This kind of early archive gap is acceptable. Proposed configurable defaults: at least 95% coverage across the full period AND at least 90% in each requested calendar-year segment, for each core variable and each lead 1–7 at every pilot location. Day 0 is reported separately. Classify `full`, `eligible_partial` (passes thresholds but has gaps), `insufficient`, `unavailable`, or `error` (unknown). Do not average across leads or variables to hide missing coverage. Preserve the full requested time axis; never silently shorten it. Flag prolonged interior gaps even when the thresholds pass. Do not accept a product with missing day-7 coverage or a missing year. These thresholds are proposed defaults, not academic requirements.
5. Produce a concise comparison of candidates, known seamless constituents/overlap, coverage, selected products (target two per category, maximum six), exclusions, estimated runtime/quota cost and any uncertainties. Rank eligible products on suitability for their category and coverage, not untested accuracy. Pilot one complete station/product with a restart/resume check before scaling. Wait for explicit approval of the selected products and thresholds before bulk extraction. Recheck coverage for every production station and report any station/product failing eligibility; never silently replace it.

## 6. Quotas, concurrency and unattended execution

Free non-commercial API limits documented on Open-Meteo pricing/terms: 600 equivalent calls/minute, 5,000/hour, 10,000/day, 300,000/month. Recheck before production. Requests with more than 10 fields or 14 days can consume fractional/multiple calls. Concurrency does not raise quota.

- Use a shared, thread-safe limiter for all workers/endpoints, with conservative budgets of 480/minute, 4,000/hour, 8,000/day and 240,000/month. Persist a timestamped usage ledger across restarts; account for attempts and retries before dispatch. Include other known usage of the same access/IP; local tracking is an estimate, not the provider's counter.
- Check the pricing calculator for request cost; use a conservative initial estimate `ceil(max(1, fields/10) * max(1, days/14))` for one model/location until verified. A full-period request with 16 fields costs approximately 115 equivalent calls under this estimate; 96 such requests cost ~11,040 per model, above the proposed daily budget. Splitting requests does not remove weighted cost. Reserve quota before dispatch; wait automatically until budget is available. If a single request exceeds a budget, split it.
- Use at most 3 workers (`ThreadPoolExecutor` is sufficient); sequential mode also configurable. Set finite connection/read timeouts. Retry transient network failures, 408, 429 and 5xx with bounded exponential backoff; honor `Retry-After`, including across all workers on 429. If throttling persists, stop new dispatches and wait conservatively or stop with resumable state. Do not retry invalid 4xx parameters blindly. Log failures.
- Save files atomically (temporary file then replace). Check existing files for requested timestamps, model, coordinates, fields and units before skipping. Failed chunks must remain resumable; use a simple manifest/ledger, not a database or service. Handle Ctrl+C cleanly. Avoid two simultaneous extractor processes sharing the same output/quota ledger.
- Run from a persistent VS Code terminal with the computer awake, internet connected and sufficient disk space. Provide commands for dry run, test, production and resume. Never circumvent limits using multiple IPs or accounts.

## 7. Files and output contract

Prefer one focused Python script (`extract_open_meteo.py`), one config, and a small test file; use `requests`, `pandas` and the standard library. Reuse an existing project layout if appropriate. No database, framework, modelling or preprocessing. CSV is the default for easy inspection; Parquet can be considered later if storage requires it.

```text
config.json
extract_open_meteo.py
test_open_meteo.py
requirements.txt
README.md
data/open_meteo/forecast/<model>/<safe_station_id>.csv
data/open_meteo/historical/<model>/<safe_station_id>.csv
reports/api_availability.csv
reports/data_quality.csv
logs/
tests/output/
```

Each forecast product has its own output directory keyed by exact API ID and independent station files, metadata and completion status. Support running/resuming any one approved model or selected subset (e.g. `--models ecmwf_ifs,icon_seamless`); no cross-model merging, overwriting or fallback. A provider-composite product stays in its own directory as returned by the API. Optional historical and extended-lead datasets remain separate.

Production wide CSV: `timestamp_utc` and selected weather fields with the exact API field names, one row per valid hour. Two variables × eight leads = 16 fields + timestamp. Full period = 1,004 days, 24,096 rows per station/model, or 2,313,216 rows across 96 stations per model. Missing values remain blank/null; precipitation zero is a valid observation of the model, not a missing value marker. No imputation, unit guessing, normalization or feature engineering.

Store companion metadata per station/model: original station code and UID, requested and returned coordinates, elevation, exact model/product ID, category, composite flag and documented constituents where known, endpoint, query parameters, units, retrieval timestamp and file coverage. Keep the original station catalogue intact; sanitize `/` in station codes for filenames and prevent collisions (UID is a suitable filename key). Preserve provider and Open-Meteo attribution. Fixed-lead offsets are not exact model publication times: do not invent initialization timestamps or claim day 0 is a historical station observation. Precipitation is accumulated over the preceding hour; later SNIRH alignment must verify its own interval convention.

## 8. Completion criteria

The agent must deliver working scripts/config, instructions with exact commands, test outputs and a concise report of failures/limitations. Automated checks: expected hourly timestamps, unique keys, correct units, equal array lengths, numeric/null values, non-negative precipitation, complete requested schema, missing-value statistics by station/model/field/lead, and successful resume without duplicate downloads. Test a retry and restart locally using mocked responses if necessary; never manufacture live test results. Confirm model coverage after bulk extraction before claiming the primary dataset is complete.

Do not start bulk production without explicit user approval after the test report. Once approved, the local script should continue unattended within quotas, preserving progress across interruptions.

## References (checked 2026-11-29)

- [Previous Model Runs API](https://open-meteo.com/en/docs/previous-runs-api) — lead offsets, model availability and variables.
- [Forecast API documentation](https://open-meteo.com/en/docs) and [model identifiers in Open-Meteo source](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Controllers/ForecastapiController.swift).
- [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
- [Single Runs API](https://open-meteo.com/en/docs/single-runs-api) — archive start, model run lengths and initialization caveats.
- [Pricing and weighted calls](https://open-meteo.com/en/pricing); [terms](https://open-meteo.com/en/terms); [licence](https://open-meteo.com/en/licence).
- [Évora historic centre coordinates — Portuguese cultural heritage inventory](https://imovel.patrimoniocultural.gov.pt/detalhes.php?code=11871259).

**Decisions and limitations:** The candidate portfolio and 95% overall / 90% per-year eligibility thresholds, model test order, CSV storage, conservative quota margins, city test point and approval gate are proposed implementation defaults. The documentation and supplied files have been inspected, but no live API requests were executed for this plan; actual archive completeness, request cost and response schema must be verified by the agent. The complete 102-station SNIRH ID list is not supplied in the summary, so coordinate reconciliation remains open.
