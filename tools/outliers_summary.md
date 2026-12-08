## 6. Summary

| # | Finding | Verdict | Action |
|---|---|---|---|
| 1 | My own parser dropped 4 stations whose names contain brackets | Bug | Fixed; 96/96 stations now match |
| 2 | Coverage collapse in 2025–26 is mostly the 76 stations **without telemetry** (97% → 17% → 0% median) | Publication lag, not broken sensors | Re-download later; keep the station mix fixed across train/test |
| 3 | 4 target stations are suspended/deactivated in the catalogue; Vendas Novas got 72% of all its rain in one hour | Suspect | Review |
| 4 | Moinhola 49.2 °C in January (3 corrupted hours); Montargil and Vale do Gaio single-hour 11–13 °C dips | Sensor errors | Excluded (5 hours) |
| 5 | Largest temperature misses: mostly coastal Comporta, plus a few multi-station days such as the 3 Aug 2025 sea-breeze front | **Real weather** | Keep; the model should learn coastal effects |
| 6 | Sousel (Feb 2024) and Évora-Monte (Mar–Apr 2024): phantom days and whole months many times their neighbours and their own forecast | Gauge errors | Excluded (days and months) |
| 7 | São Barnabé Nov 2025: 6× its neighbours, but it was Storm Claudia and the forecast agreed | **Real extreme** | Keep |
| 8 | Castelo de Vide 195 mm on 9 Oct 2024; the same gauge reads ~0 mm in Jan–Feb 2026 | Unreliable gauge | Oct 2024 under review; dead months excluded |
| 9 | 21 station-months at 18 stations with ≤ 5 mm while their 5 nearest stations had ≥ 30 mm | **Dead gauges reporting 0.0** | Excluded |
| 10 | Constant 0.1 mm for 12–22 h at several stations | Drizzle or a dripping gauge | Keep, low impact |
| 11 | ECMWF rain is 3-hourly totals spread over 3 hours (6-hourly at leads 6–7); temperature is 3-hourly (6-hourly at leads 6–7), smoothly interpolated to hourly | Property of the source | Model rain at 3-hourly or daily resolution; give the model the hour of day |
| 12 | Forecast runs sometimes disagree by 11 °C for the same hour (19 Sep 2025) | Real forecast uncertainty | Keep; useful signal for a model given several leads |

Temperature data is clean: only 5 hours are excluded. Precipitation has the real problems, and the most dangerous ones (dead gauges) look like valid zeros, so they can only be found by comparing with neighbouring stations. All flags are in `data/clean/snirh_quality_flags.csv`. Apply them to training data, and report test scores with and without them.
