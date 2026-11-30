# Open-Meteo acquisition validation

Updated 2026-11-29 after the user's instruction to obtain six viable families and allow different forecast horizons by model. **Six distinct forecast families now pass the four-location pilot. Bulk extraction has not started.**

## Selection and revised criteria

The period remains **2024-01-01 through 2026-09-30**, inclusive: 1,004 days and 24,096 expected UTC hours per location/product. Both precipitation and temperature must pass separately at every configured positive horizon and pilot location. Overall completeness remains **95%**. The yearly minimum changes from **90% to 89%**, explicitly retaining IFS 0.25-degree through day 7. Day 0 is gathered as supplementary model output.

Different products now use their own verified archived horizons. We do not count an unsupported day 7 as a mandatory failure for a shorter-horizon product. No dates are silently removed, gaps filled, negative precipitation clipped or failed requests reclassified as archive nulls.

| Selected product | Family | Required archived horizons | Worst overall coverage | Worst yearly coverage | Locations |
| --- | --- | --- | ---: | ---: | ---: |
| `jma_gsm` | JMA GSM | Days 1-7 | 98.3815% | 94.6886% | 4 |
| `cmc_gem_gdps` | GEM | Days 1-7 | 96.5637% | 93.3060% | 4 |
| `ncep_gfs_seamless` | GFS | Days 1-7 | 97.5598% | 93.3060% | 4 |
| `ecmwf_ifs025` | IFS | Days 1-7 | 95.4889% | 89.0710% | 4 |
| `icon_global` | ICON | Days 1-6 | 97.3398% | 93.5792% | 4 |
| `meteofrance_arpege_world` | ARPEGE | Days 1-3 | 97.5681% | 94.3989% | 4 |

These minima are over both variables, every required horizon and all four locations; yearly minima include the requested January-September 2026 segment. They establish pilot completeness, not forecast accuracy or availability at every one of the 96 target stations. All six contain some gaps.

[Selection JSON](model_selection.json), [field/location detail](api_availability.csv), [updated aggregates](model_comparison.csv).

The wider actual city probes returned entirely null day 7 for ICON and entirely null days 4-7 for ARPEGE. Those diagnostic columns remain preserved in their original city CSV/raw evidence. Subsequent station requests use ICON's 14 weather fields and ARPEGE's eight fields. Old extra columns are preserved on resume; they do not become mandatory fields merely because a wider probe was previously saved.

Physical forecast length differs from archived offsets: Open-Meteo's source gives ICON runs up to 180 hours and ARPEGE runs up to 102/114 hours, while Previous Runs retains days 1-6 and 1-3 respectively. These source-derived expectations agree with the actual responses. Forecasts advertised as lasting 15/16 days do not establish archived availability at those leads for 2024-2026. This extractor still uses Previous Runs offsets no greater than 7; extended Single Runs remain disabled. [ICON source](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Icon/IconDownloadDomains.swift), [ARPEGE source](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/MeteoFrance/MeteoFranceDomain.swift), [storage source](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Helper/OmFileSplitter.swift), [Previous Runs documentation](https://open-meteo.com/en/docs/previous-runs-api).

The six labels represent different underlying families. GFS Seamless is a composite; over Portugal its forecast backbone is GFS, and it is not counted again as another GFS product. ARPEGE World covers Portugal and is an active operational product; regional/resolution alternatives from the same family are not additional models. Geographic suitability does not prove accuracy. [Meteo-France documentation](https://open-meteo.com/en/docs/meteofrance-api), [provider operational description](https://meteofrance.com/presse/des-modeles-meteorologiques-plus-performants).

## Coordinates, altitude and time

| Pilot location | UID / SNIRH code | Latitude | Longitude | Supplied elevation |
| --- | --- | ---: | ---: | ---: |
| Evora city test point | `evora_city` / none | 38.572157 | -7.908406 | API terrain default |
| MONTALVAO | `920685500` / `16L/01UG` | 39.589 | -7.526 | 303 m |
| COMPORTA | `920685264` / `23E/01C` | 38.380941 | -8.789834 | 2 m |
| SAO BARNABE | `920685670` / `29I/01UG` | 37.359073 | -8.163492 | 259 m |

Every catalogue-station request sends the supplied elevation explicitly, with land-cell selection. All saved station responses echo the requested elevation. Metadata retains station identity, requested coordinates/elevation and returned grid coordinates/elevation. Coordinates remain anchored to the SNIRH station; returned grid coordinates can differ. The original catalogue datum has not been independently verified against the API's expected WGS84 convention. Previous station downloads using default terrain elevation remain preserved separately and are not reused under the new altitude policy.

SNIRH timestamps use the user-confirmed fixed GMT+0/UTC convention; no Portugal daylight-saving conversion is applied. Instantaneous versus hourly-average interpretation remains deferred. Acquisition performs no forecast/SNIRH comparison.

## Missing values and exclusions

Counts below sum both variables and configured positive horizons across four locations. A field-hour is one variable/horizon/hour, not a distinct timestamp or a station observation.

| Selected product | Null field-hours | Invalid negative precipitation field-hours | Longest interior gap in any field |
| --- | ---: | ---: | ---: |
| JMA GSM | 8,904 | 642 | 318 h |
| GEM Global | 32,416 | 0 | 264 h |
| GFS Seamless | 28,896 | 0 | 0 h |
| IFS 0.25-degree | 50,704 | 0 | 129 h |
| ICON Global | 26,656 | 0 | 77 h |
| ARPEGE World | 12,340 | 0 | 89 h |

JMA's negative precipitation values are retained and flagged, and excluded from valid coverage. Zero precipitation is valid. A zero interior-gap length does not imply a gap-free archive: GFS's gaps occur at the beginning of the requested series.

CMA remains excluded: its worst full-period field coverage is 54.3700%, with zero coverage in 2026 for some longer leads. Operational AIFS Single remains excluded from this period because 2024 is absent (worst overall 56.8476%). UKMO's earlier wider pilot also had substantial gaps in shorter horizons, beyond the unsupported day 7. Legacy IFS 0.4-degree and experimental AIFS are not used to fill slots; discontinued products, aliases and duplicate families remain excluded. [Replacement research and primary sources](replacement_model_research.md).

## Historical support products

Archive `era5` and archive `ecmwf_ifs` both have **100% overall and yearly completeness**, zero nulls and zero invalid negative precipitation values, for both variables at all four locations throughout the original period. They remain separate gridded historical products, without forecast-horizon suffixes. SNIRH station observations remain the historical observations; these two products are not additional forecast families.

[Historical selection](historical_selection.json), [historical coverage](historical_availability.csv).

## Acceptance, response times and quotas

The original Evora `ecmwf_ifs` acceptance on 2026-05-01 remains **failed for missing values**, while its structure passes: HTTP 200, 24 rows by 17 columns, complete timestamps and matching `Test_?vora.csv` schema. Precipitation days 2, 3 and 6 each contain 24 nulls (72 missing field-hours). All temperature horizons are populated. The acceptance command continues to request the original days 0-7 independently of model-specific production ranges. [Acceptance evidence](../tests/output/evora_acceptance.metadata.json).

The preserved three-request benchmark measured **0.7721 s sequentially** and **0.3619 s concurrently**, with HTTP 200 and agreement against each product's own sequential response. This cache/network-sensitive result does not establish bulk throughput. [Concurrency evidence](../tests/output/concurrency.json).

| Product | Minimum / median / maximum full-period HTTP response time |
| --- | --- |
| JMA GSM | 0.541 / 0.632 / 0.789 s |
| GEM Global | 0.716 / 0.790 / 14.001 s |
| GFS Seamless | 0.683 / 0.717 / 2.738 s |
| IFS 0.25-degree | 0.622 / 1.856 / 3.935 s |
| ICON Global | 1.359 / 2.308 / 3.765 s |
| ARPEGE World | 0.926 / 2.219 / 2.909 s |

These measurements include reused city requests. ICON and ARPEGE city probes requested 16 fields to diagnose their boundaries; subsequent station requests used their smaller configured ranges. Response times exclude local quota waits and CSV processing.

This revision made **10 successful HTTP 200 requests**, reserving **979 estimated equivalent calls**: one wider ARPEGE city probe (115) and nine station requests (864). The limiter waited when required; no 429 response was observed. Across all session history there are 96 attempts, 90 HTTP 200 responses and six earlier local SSL/socket failures before an HTTP response, with **6,116 locally reserved equivalent calls**. The older unsent failures account for 12 of those reserved calls; provider-side billing/counters cannot be inferred exactly. Recorded rolling peaks are 480/minute, 3,165/hour and 6,116/day and rolling month, within the conservative configured budgets of 480/4,000/8,000/240,000. [Request log](../logs/api_requests.jsonl), [usage ledger](../logs/api_usage.json).

The conservative estimate is `ceil(max(1, fields/10) * max(1, days/14))`: a full-period 16-field request reserves 115, ICON's 14 fields reserve 101, ARPEGE's eight fields reserve 72, and a two-field historical request also reserves 72. Local estimates do not discover other usage sharing the public IP. [Provider pricing and quotas](https://open-meteo.com/en/pricing).

After approval, reusing the three matching real pilot stations per selected product leaves:

| Dataset | Remaining HTTP requests | Estimated equivalent calls |
| --- | ---: | ---: |
| Six forecast products | 558 | 58,869 |
| Two historical products | 186 | 13,392 |
| Total | 744 | 72,261 |

This is about 9.03 full 8,000-call daily allowances before retries or external usage. Actual calendar duration also depends on current usage and rolling limits; short-request response timings do not remove those limits. No bulk schedule or extraction has been initiated.

## Implementation verification and approval state

**29 offline tests pass.** They exercise heterogeneous request horizons and costs, per-variable/per-year eligibility, changed-horizon production blocking, saved-column preservation, independent resumption, altitude identity, retries/quotas and the unchanged original acceptance range. [Actual offline output](../tests/output/offline_validation.txt).

All **26 forecast and eight historical checkpoints** passed content-hash/time-axis checks and resumed with **zero additional API attempts**. Station response elevations match the supplied values; no pending writes remain. The updated availability files contain 376 forecast and 16 historical field/location rows. The 26 forecast checkpoints include the two rejected city products; the selected six contribute 24 pilot checkpoints. [Verification snapshot](../tests/output/final_validation.json).

`config.models` and `config.historical_models` remain empty. Selection JSON records `bulk_approved: false` and the six-family target is met. Both production directories remain absent. Each product retains its own extraction/resumption state and output directory. Bulk extraction still requires the user's explicit approval.

The previous code, configuration and reports were preserved in [before_six_model_relaxation.zip](before_six_model_relaxation.zip). Original plans, catalogues, SNIRH inputs and earlier wider diagnostic responses remain preserved. [README and commands](../README.md), [latest project decisions](../PROJECT_CONTEXT.md).
