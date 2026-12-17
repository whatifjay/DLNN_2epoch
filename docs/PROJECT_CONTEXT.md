# Project context

## Daily rainfall categories for agricultural backtesting

Recorded 17 December 2026 for the forthcoming agricultural backtest review. Use the daily rainfall total `r` in mm. At 1, 5 and 20 mm, assign the higher category.

| Category | Daily rainfall |
|---|---:|
| Dry | r = 0 |
| Drizzle | 0 < r < 1 |
| Wet | 1 ≤ r < 5 |
| Rainy | 5 ≤ r < 20 |
| Stormy | r ≥ 20 |

Missing daily totals remain unclassified. These proposed categories describe daily rainfall amount. Assess their use in workday and work-window rules during the agricultural backtest review. The archived score and backtest definitions continue to apply to their existing results.

## Historical Open-Meteo acquisition decisions

Updated 2026-11-29. These are the user's latest decisions for the Open-Meteo gathering workload. Read this file together with `open_meteo_extraction_plan_v2.md`; these later decisions take precedence where they change that plan.

- **Scope:** data acquisition and its structural/completeness validation only. Comparing forecasts or Open-Meteo historical products against SNIRH, assessing forecast accuracy, modelling and feature engineering are outside this workload.
- **Historical observations:** "historic data" means the station observations supplied by SNIRH. Open-Meteo historical products are additional gridded model data and must retain separate identities and directories.
- **SNIRH time convention:** fixed **GMT+0 / UTC**, as confirmed by the user. Do not apply Portugal's daylight-saving changes or infer the `Europe/Lisbon` civil-time convention.
- **Measurement intervals:** whether SNIRH temperature values are instantaneous or hourly averages will be confirmed later. This unresolved comparison detail does not block gathering the source data as supplied.
- **Forecast selection:** obtain **six different viable model families**. The user's latest instruction takes priority over the earlier acceptance of fewer families: relax definitions where necessary, including different horizons by model, to reach six. The original two-global/two-seamless/two-Portugal category split is flexible. Do not count aliases, multiple resolutions of the same family or seamless fallbacks to an already selected family as independent models. Do not select discontinued products.
- **Coverage and period:** retain 2024-01-01 through 2026-09-30 inclusive and 95% overall completeness. The revised implementation uses **89% in each requested year segment**, one percentage point below the original 90%, to retain IFS 0.25° through day 7. Both `precipitation` and `temperature_2m` must pass for every configured positive lead at every pilot location. Do not fill missing values or shorten the period to create eligibility.
- **Per-model horizons:** the six pilot-eligible products are `jma_gsm`, `cmc_gem_gdps`, `ncep_gfs_seamless` and `ecmwf_ifs025` at days 0-7; `icon_global` at days 0-6; and `meteofrance_arpege_world` at days 0-3. Day 0 remains supplementary. `model_lead_days` records the shorter ranges; a seven-day range is no longer mandatory for every product. All six passed the full-period pilot at the city and three catalogue stations with explicit station altitude. This is not production approval or confirmation for all 96 stations.
- **Longer horizons:** physical forecast lengths of 15/16 days do not prove archived support at those leads. Previous Runs retention differs from an individual model run's forecast extent. Single Runs and extended leads remain disabled and require separate validation and approval.
- **Altitude:** use the station catalogue's supplied altitude explicitly when requesting forecast and historical products at that station's coordinates. Preserve the original altitude and coordinates, the requested elevation and the API-returned location/elevation in metadata. The Evora city acceptance point remains a distinct test point, not a catalogue station.
- **Historical support:** add two explicit viable Open-Meteo Historical Weather products if both requested variables and the period are supported; otherwise retain ERA5 alone. The candidates are `era5` and archive `ecmwf_ifs`. They have no forecast-lead suffixes and are not additional members of the six-forecast-family count.
- **Preservation:** keep supplied plans, SNIRH source files, original station catalogues and working outputs intact. Keep each product's extraction and resumption independent. Maintain the original input files and keep subsequent context/report additions separate. New raw responses receive a query/endpoint/SHA-256 `raw/*.request.json` proof before CSV checkpoint commit, allowing verified raw recovery without another API request if interrupted between those writes. Preserve older raw files without proof and existing valid CSV checkpoints; responses not yet persisted with proof may need repeating.
- **Approval:** after reviewing the results, the user attempted `extract --models ecmwf_ifs025`, authorising production for **`ecmwf_ifs025` only**. Enable that product in `config.models`; other forecast products and all historical products remain unapproved. The user runs extraction from their terminal; configuration/preflight fixes must not launch an additional extractor process.
- **Quota display:** show one self-updating quota/cooldown line refreshed every ten seconds in the interactive terminal, with the reason for the wait. Keep Ctrl+C responsive and preserve completed requests on interruption.
- **Quota accounting:** for one location/product use `ceil(max(1, (fields / 10) * max(1, days / 14)))`. At 1,004 days, reserve 115 equivalent calls for 16 fields, 101 for 14, 58 for eight, and 15 for two. The earlier eight/two-field estimates of 72 were inflated. Preserve the existing usage ledger; do not retroactively rewrite estimates without server evidence. Capture server cost/rate-limit/reset headers when present and reconcile a new attempt's reservation when the server supplies a valid actual cost.
- **Server-observation mode:** provide opt-in `--quota-mode server` for ordinary approved extraction, skipping local estimated caps and using one worker while honouring server limit/reset information, HTTP 429 cooldowns and bounded retries. Both modes wait for a supplied server reset if its remaining allowance cannot cover the next request. Log costs, rate-limit headers (including `X-RateLimit-Window`) and the quota mode to `logs/api_requests.jsonl` for later review. Keep usage in `logs/api_usage.json` and persist server cooldown/quota/reset state separately in `logs/api_pause.json`. Do not send dummy/stress requests or start extraction automatically. Default `local` mode retains the conservative local caps. Neither mode changes dataset identity or invalidates completed checkpoints; only unsaved/outstanding work is requested.

Four-location pilots confirm the six-family portfolio under the revised criteria. The remaining 93 catalogue stations still require validation during explicitly approved production. Do not fabricate values, hide gaps or describe untested station coverage as confirmed.
