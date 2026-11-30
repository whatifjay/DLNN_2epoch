# Replacement model research

Checked 2026-11-29. This note separates source-derived constraints from live measurements. The user's latest instruction prioritises six viable families and permits a different horizon range for each product. The complete pilot report and saved API responses determine eligibility; city results do not establish untested station coverage.

The revised target is **six distinct viable forecast families**, with flexible category allocation. The period remains **2024-01-01 through 2026-09-30** inclusive. Overall completeness stays at **95%**; the implementation reduces the yearly threshold from 90% to **89%**, allowing IFS 0.25-degree forecasts to retain day 7. Each variable at each configured positive lead must pass at every pilot location. Day 0 remains supplementary. Missing values remain missing; aliases and cross-model substitutions cannot create another family.

The confirmed pilot selection is JMA GSM, GEM Global and GFS Seamless at days 0-7; IFS 0.25-degree at days 0-7; ICON Global at days 0-6; and ARPEGE World at days 0-3. **All six passed the full-period city and three catalogue-station pilots**, including explicit catalogue altitudes. This confirms pilot eligibility, not availability at all 96 target stations. Bulk extraction remains unapproved.

## Candidates and constraints

| Product/family | Evidence and implication |
|---|---|
| `ecmwf_ifs025` | Open-Meteo documents archive availability from 2024-02-03. Across four pilot locations and days 1-7, minimum completeness is **95.4888778% overall** and **89.0710383% per year**. It passes the revised 95%/89% rules. The one-point yearly relaxation is explicit; the original 90% result is not being reclassified as a pass under its old threshold. |
| `icon_global` | Across four locations and configured days 1-6, minimum completeness is **97.3398074% overall** and **93.5792350% per year**. The full-period city diagnostic returned **0% day-7 coverage**. Source explains the boundary: the longest ICON Global runs extend to 180 hours, and the writer uses an exclusive range ending at the integer number of complete days. Approximately 181 hourly steps yield `1..<7`, storing days 1-6. Configure days **0-6**. |
| `meteofrance_arpege_world` | Active global ARPEGE product, covering Portugal, with both variables stored in Previous Runs and documented archive availability from **2024-01-02**. Across four locations and days 1-3, minimum completeness is **97.5680611% overall** and **94.3989071% per year**. The wider city diagnostic found days 4-7 entirely null. Source lengths of 102/114 hours result in retained offsets 1-3. Configure days **0-3**; this is the sixth eligible family. |
| `cma_grapes_global` | The documented archive starts 2023-12-31 and the model offers ten-day forecasts. Nevertheless, the full-period live Evora request returned a worst core-field coverage of **54.3700% overall** and **0% for at least one year segment**, failing eligibility. Official CMA API documentation currently also warns about unreliable upstream downloads. |
| `ecmwf_aifs025_single` | The documented archive starts 2025-02-20. The full-period live Evora request returned **56.8476% overall** and **0% for at least one year segment**, confirming that it fails the required period. It is a different forecast method from IFS, but product diversity does not overcome missing history. |
| Legacy experimental `ecmwf_aifs025` | First integrated into Open-Meteo on 2024-02-28, according to the official repository's integration commit. That date already leaves more than 10% of 2024 before integration, absent earlier backfill. More decisively, ECMWF documents that operational AIFS Single v1 replaced the previous experimental model v0.2.1 on **2025-02-25**. This accepted legacy ID must not be represented as an active alternative to the current AIFS Single product. |
| GFS GraphCast (`gfs_graphcast025` / `ncep_gfs_graphcast025`) | First integrated on 2024-04-02. No earlier Open-Meteo archive backfill has been established, so it is not a credible remedy for the 2024 threshold. The NOAA-managed AWS registry documents that AIGFS/AIGEFS replaced EAGLE SOLO/Ensemble operationally in December 2025, while the bucket continues hosting experimental development. That does not prove the old GraphCastGFS product currently remains active. Current Open-Meteo AIGFS/HGEFS archives are documented from 2026-01-07. |
| Legacy `ecmwf_ifs04` | The accepted ID reads its own old 0.4-degree store; it is not an automatic bridge to `ecmwf_ifs025`. ECMWF discontinued the 0.4-degree distribution in November 2024. The live Evora test returned **40.500498% overall** and **0% for at least one requested year segment**. Excluded both as discontinued and as incomplete. |
| Other Meteo-France products | `meteofrance_arpege_europe` is a higher-resolution ARPEGE alternative covering Portugal, not an extra family alongside ARPEGE World. AROME has a shorter horizon and a regional domain; it is not needed to fill the six-family portfolio. |
| DMI, KNMI, MET Norway and GeoSphere seamless products | Source composition includes ECMWF IFS as a global/longer-lead backbone. Their regional components do not create an independent longer-range family over Alentejo. An additional product label must not be counted as another independent IFS family. |
| Individual ensemble members | The Ensemble API documents only three days of historical access. Ensemble members or ensemble means also do not automatically count as independent model families. Their fixed-lead 2024 coverage must not be assumed. |

The original JMA, GEM and GFS products remain separate families. Selecting a seamless label from one of those providers instead of its global component can change the product identity; selecting both cannot create another family. No missing values may be silently replaced with another product.

## Physical forecast length versus archived offsets

A physical run may extend beyond the last offset available through Previous Runs. ICON reaches 180 hours but stores offsets 1-6; ARPEGE reaches 102/114 hours but stores offsets 1-3. The current source computes an exclusive previous-day range from the integer number of complete days in the downloaded run. Live city responses confirmed those boundaries.

Some models advertise physical forecasts up to 15 or 16 days. This does not establish archived day-8 to day-16 availability for the requested period. The current extractor uses Previous Runs with per-model offsets up to day 7. Single Runs and extended horizons remain disabled and would require separate archive/support testing and approval.

## Historical support products

Use the **Historical Weather API** (`/v1/archive`) with explicit `era5` and `ecmwf_ifs` IDs. Both products have already passed full-period checks at four locations with **100% completeness** for both variables and every year segment. They are separate historical gridded model datasets, with no forecast-lead suffixes. Archive IFS availability is different from the fixed-lead IFS archive.

The official historical variable table supports both requested variables for ERA5 and IFS. ERA5-Land does not independently provide precipitation in this API; CERRA ends in June 2021; IFS Assimilation Long-Window omits precipitation. Those alternatives do not satisfy both variables across the requested period. ERA5 and IFS are model-derived historical support, while the supplied SNIRH station records remain the historical observations. No comparison against SNIRH is part of acquisition.

## Primary sources

- [Previous Model Runs API](https://open-meteo.com/en/docs/previous-runs-api): fixed lead offsets, products and archive caveats.
- [Historical Forecast availability table](https://open-meteo.com/en/docs/historical-forecast-api#data-availability): documented product archive start dates. Historical Forecast itself must not substitute for Previous Runs.
- [CMA API](https://open-meteo.com/en/docs/cma-api): ten-day forecasts and upstream reliability warning.
- [Previous Runs storage range](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Helper/OmFileSplitter.swift#L357) and [ICON forecast steps](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Icon/IconDownloadDomains.swift#L67): reason to expect missing ICON day 7. These are current source details and may change.
- [ARPEGE forecast lengths](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/MeteoFrance/MeteoFranceDomain.swift#L283) and [stored variables](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/MeteoFrance/MeteoFranceDomain.swift#L411): physical run lengths and temperature/precipitation retention.
- [Open-Meteo Meteo-France API](https://open-meteo.com/en/docs/meteofrance-api) and [current Meteo-France operational description](https://meteofrance.com/presse/des-modeles-meteorologiques-plus-performants): active ARPEGE global product, domain and variables.
- [Model mappings and seamless constituents](https://github.com/open-meteo/open-meteo/blob/main/Sources/App/Controllers/ForecastapiController.swift): exact product IDs, separate legacy stores and ECMWF-backed composites.
- [Experimental AIFS integration, 2024-02-28](https://github.com/open-meteo/open-meteo/commit/ba91fef5f69baad48abc3b398e3310a7b77d655f) and [GraphCast integration, 2024-04-02](https://github.com/open-meteo/open-meteo/commit/6f5d489254a2a7815b71b573a2b0fee73ba9c0f6): implementation dates, not direct proof of archive completeness.
- [ECMWF AIFS Single v1 implementation](https://confluence.ecmwf.int/spaces/FCST/pages/496875126/Implementation+of+AIFS+Single+v1): operational AIFS replaced the experimental version on 2025-02-25.
- [NOAA EAGLE registry](https://registry.opendata.aws/noaa-nws-graphcastgfs-pds/): operational replacement, legacy production dates and continuing experimental-development caveat.
- [ECMWF notice on retiring 0.4-degree data](https://confluence.ecmwf.int/pages/viewpage.action?pageId=505100874): preserved official notice of November 2024 discontinuation.
- [Meteo-France API](https://open-meteo.com/en/docs/meteofrance-api): forecast lengths.
- [Ensemble API](https://open-meteo.com/en/docs/ensemble-api): historical retention limit.
- [Historical Weather sources and variable support](https://open-meteo.com/en/docs/historical-weather-api#data-sources): ERA5, IFS and excluded historical alternatives.

The six-family portfolio has passed the revised per-model horizon and 95%/89% rules at all four pilot locations. Prior criteria/results are preserved in [before_six_model_relaxation.zip](before_six_model_relaxation.zip). Preserve the original plans as supplied; [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md) records the later policy. Production remains subject to explicit approval, and its remaining stations require their own completeness checks. Do not fill gaps with fabricated values or cross-model substitutions.
