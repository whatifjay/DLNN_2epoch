# Open-Meteo model and station documentation

Documentation checked on 2026-11-29. This report records source documentation and local station reconciliation. Live API coverage and timings must be taken from the accompanying availability results; a documented model or archive start does not prove usable coverage.

## Candidate portfolio

The six candidates represent six providers and meet the requested category structure before applying the live coverage thresholds. Geographic suitability concerns domain, resolution and forecast range. Forecast accuracy against SNIRH has not been evaluated.

| Category | Exact API product ID | Documented properties | Implication for Portugal |
| --- | --- | --- | --- |
| Non-European global | `jma_gsm` | Japan; global; about 55 km; 11-day forecast; native 6-hourly data interpolated hourly. | Independent provider, relatively coarse grid. [JMA documentation](https://open-meteo.com/en/docs/jma-api) |
| Non-European global | `cmc_gem_gdps` | Canada; global; about 15 km; 10-day forecast; native 3-hourly data interpolated hourly. | Global coverage includes Portugal; no claimed local accuracy advantage. [GEM documentation](https://open-meteo.com/en/docs/gem-api) |
| Explicit seamless | `icon_seamless` | DWD ICON Global, ICON EU and ICON D2 composite. EU: about 7 km and five days; Global: about 11 km and 7.5 days. | EU covers Portugal at shorter offsets; Global supplies longer offsets. D2 does not cover Portugal. [ICON documentation](https://open-meteo.com/en/docs/dwd-api) |
| Explicit seamless | `ncep_gfs_seamless` | NOAA global GFS with North American regional components; GFS about 13 km and 16 days. | Regional components do not cover Portugal, so the requested core fields effectively use GFS. [NOAA documentation](https://open-meteo.com/en/docs/gfs-api) |
| Portugal suitability | `ecmwf_ifs` | IFS HRES global forecast at 9 km. | Fine global grid and sufficient documented forecast range. [ECMWF documentation](https://open-meteo.com/en/docs/ecmwf-api) |
| Portugal suitability | `ukmo_global_deterministic_10km` | Global forecast, about 10 km and seven days. | Day 7 needs particular live scrutiny. Native steps become three-hourly after 54 hours and six-hourly after 144 hours, then are interpolated hourly. The open feed has four hours of additional delay. [UKMO documentation](https://open-meteo.com/en/docs/ukmo-api) |

Hourly returned values are not necessarily independent native hourly forecasts. Precipitation represents the preceding hour; zero is valid. Align SNIRH observations using its own verified interval convention.

## Composite identity and overlap

Keep each exact requested product in its own directory. ICON Seamless is not independent evidence of ICON Global or ICON EU. Do not add either constituent as another portfolio slot. ICON EU's documented source grid includes Alentejo; D2 starts north of Portugal. [ICON source domains](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Icon/Icon.swift)

The current controller maps `ncep_gfs_seamless` to GFS 0.13-degree/0.25-degree sources and HRRR CONUS. General NOAA documentation discusses newer RRFS products, so do not assert that RRFS participates in this exact named product. Portugal has no regional-component benefit. The controller maps `ecmwf_ifs` to the ECPDS IFS forecast domain, separately from `ecmwf_ifs_analysis`; no manual cross-product fallback is permitted. [Controller source](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Controllers/ForecastapiController.swift)

## Archive and lead semantics

Previous Runs documents day N as a fixed N-times-24-hour offset before valid time, up to day 7. Returned timestamps are valid times. Do not infer an initialization time, publication time or operational availability time. Day 0 remains model output. Most offset archives start January 2024, with some added later; JMA is documented from 2018 and GFS temperature from March 2021. The Historical Forecast table describes a stitched time series and does not establish previous-day completeness. [Previous Runs documentation](https://open-meteo.com/en/docs/previous-runs-api)

For 2024-01-01 through 2026-09-30, expected coverage is 24,096 UTC hours: 8,784 in 2024, 8,760 in 2025 and 6,552 in January-September 2026. Each core variable at each lead 1-7 must individually meet at least 95% overall and 90% in each year segment at every pilot location. Do not average fields or leads together. A failed request means unknown coverage; genuine nulls mean missing archive values. Do not shorten the requested axis or impute gaps. Numerical model selection remains subject to those live results.

## Exclusions and alternatives

Do not select discontinued BOM ACCESS-G or KMA products, retired NAM, automatic `best_match`, or duplicate families such as IFS 9 km plus IFS 25 km. Current product documentation identifies the discontinuations. [Current product list](https://open-meteo.com/en/docs)

CMA GRAPES is a possible non-European global alternative, but its documentation currently warns about severe upstream download unreliability. It requires its own live coverage test before any substitution. [CMA documentation](https://open-meteo.com/en/docs/cma-api) Météo-France ARPEGE/AROME products have a four-day maximum and cannot supply all requested seven-day offsets. [Météo-France documentation](https://open-meteo.com/en/docs/meteofrance-api)

## Quota and licence

Free non-commercial quotas are 600 equivalent calls/minute, 5,000/hour, 10,000/day and 300,000/month. Calls are weighted fractionally above ten fields or fourteen days. One location/model, sixteen fields and 1,004 days gives an estimated 114.742857 equivalent calls; reserve 115 conservatively. Twenty-four full-period requests reserve 2,760; 96 stations times six products reserve 66,240 before retries. A local 8,000/day budget therefore needs at least nine daily budget windows for that full six-product workload. These are estimates, not provider counter readings. Concurrency does not increase quota. [Pricing and call weighting](https://open-meteo.com/en/pricing)

UKMO data use CC BY-SA 4.0; retain that distinction in redistribution metadata. [UKMO licence notice](https://open-meteo.com/en/docs/ukmo-api) Preserve Open-Meteo and originating-provider attribution. [Open-Meteo licence](https://open-meteo.com/en/licence)

## Local station reconciliation

At inspection, `alentejo_station_coordinates_all.csv` was absent. The supplied `stations_meteorologica_in_use.csv` contains exactly 96 distinct codes: 92 ATIVA, two SUSPENSA and two DESATIVADA, all with coordinates. It is the verified source for the intended 96-location extraction. `Master Reference Index.txt`, `AGENTS.md` and `PROJECT_CONTEXT.md` were also absent from this workspace at inspection; their contents were not verified.

The scan used the station-header/filename code union, recognizing UTF-8 or Latin-1 and deduplicating station codes across combined, yearly and test exports. It read 324 native station exports under `snirh_downloads_v4`, skipped one non-export CSV, and reported no parsing errors. The resulting 102 unique codes reproduce 102 hourly precipitation headers and 19 hourly temperature headers. The generated CSV was independently checked with the existing `snirh_header_counts.read_headers` function using the available QGIS Python interpreter: all 102 code sets, per-station file counts and both header flags matched exactly. These counts describe header presence, including potentially empty observation columns.

All 96 target catalogue codes occur in the downloaded exports. Six additional downloaded codes are outside that catalogue; all six have hourly temperature headers. Thus only 13 of the intended 96 locations have an hourly temperature header. No claim of actual observation completeness follows.

| Extra SNIRH code | Station name verified in `stations_meteorologica.csv` | Supplied latitude | Supplied longitude |
| --- | --- | --- | --- |
| `19H/02C` | BARRAGEM DE MONTARGIL | 39.051 | -8.173 |
| `23I/01C` | ALCÁÇOVAS | 38.390412 | -8.151349 |
| `24F/01C` | GRÂNDOLA | 38.171168 | -8.55914 |
| `24I/01C` | VIANA DO ALENTEJO | 38.328469 | -8.006624 |
| `24I/03C` | BARRAGEM DE ODIVELAS | 38.183 | -8.112 |
| `26M/01C` | HERDADE DE VALADA | 37.948079 | -7.432439 |

`station_reconciliation.csv` records each code's target match, catalogue identity/coordinates, observed header flags, export count and example path. The six extras' identities and coordinates are recorded in separate `broader_catalogue_*` columns with provenance `stations_meteorologica.csv`. Their target-catalogue columns remain blank. Coordinates were read from supplied files; the target catalogue has not been expanded or changed.

Bulk extraction remains subject to explicit user approval of the live results and final product selection.
