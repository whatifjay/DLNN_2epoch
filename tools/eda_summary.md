## 8. Summary

This notebook uses the observations **as downloaded**. Data errors are handled in `eda_outliers.ipynb`, and the cleaned, correctly aligned forecast-vs-observation comparison (rain categories, storms) is in `eda_forecast_vs_reality.ipynb`.

**Inputs (ECMWF forecasts): in good shape.**
- About 96% of hours are available at every lead. The blanks are at the start of the archive (Jan to early Feb 2024), plus one 10-day gap in **lead-0** precipitation from 19 Feb 2024.
- The 96 stations fall in only **42 grid cells**. Stations in the same cell get **identical precipitation forecasts**; temperature differs only through the altitude adjustment. A model therefore sees less spatial variety than "96 stations" suggests, and **station-based validation splits must group by grid cell**, or the same inputs leak between train and test.
- The source is 3-hourly (6-hourly at leads 6–7), interpolated to hourly (`eda_outliers.ipynb` §4).
- Leads are strongly correlated, and the error grows with lead: temperature MAE goes from 1.08 °C at lead 0 to 2.26 °C at lead 7, and daily precipitation MAE from 1.1 to 1.7 mm.

**Targets (SNIRH observations): the limiting factor.**
- Coverage collapses after January 2025. Matched precipitation goes from 96 stations in 2024 to 35 in 2026. The drop is mostly the 76 stations **without telemetry**, whose data has not been published since early 2025 (see `eda_outliers.ipynb`).
- Hourly temperature exists at only 13 of the 96 forecast stations (about 204k matched hours). Six further SNIRH stations with good temperature records (Montargil, Alcáçovas, Grândola, Viana, Odivelas, Valada; ~140k hours) aren't in the forecast download. Requesting their forecasts would grow the temperature dataset by about two thirds.
- Quality flags are empty, but there are clear errors: a 49.2 °C reading in January at Moinhola, gauges recording hundreds of mm that no other station saw, and dead gauges reporting 0.0 for weeks.

**Forecast vs observation.**
- Time alignment: SNIRH temperature matches the forecast **one hour earlier** at 12 of 13 stations and in both seasons (coastal Comporta is the exception). This is consistent with end-of-hour stamps of hourly averages, not a timezone problem.
- Temperature, correctly aligned: lead-1 MAE **1.14 °C**, bias +0.32 °C, correlation 0.977. The remaining daily-cycle bias is modest: about −0.6 °C (forecast too cool) in the late morning to +0.8 °C (too warm) in the evening. The forecast is also too warm in summer (+0.6 to +0.7 °C in Jul–Sep). Without the shift, these biases look twice as large, but that is mostly timing.
- Precipitation: the forecast rains too often (21% of days wet vs 17% observed, frequency bias 1.27) and has more rain overall (~650 vs ~500 mm/year on the same station-days), but it catches 88% of wet days. Hourly rain is zero-inflated and weakly correlated (r ≈ 0.32), so daily totals or rain categories are better first targets.

**Before modelling:**
1. Exclude the faulty readings in `data/clean/snirh_quality_flags.csv` (training data; report test scores with and without).
2. Join temperature with a one-hour shift: observation at T ↔ forecast at T−1.
3. Start with temperature correction: one row per station-hour, with the forecast, hour and day of year as sin/cos, and station altitude/lat/lon as inputs. Predict the observed value or the forecast error.
4. Split by time, keeping the same stations and covering all seasons in every split (e.g. train Feb 2024–Jan 2025, validate Feb–Jun 2025, test Jul 2025 onward, and check the station mix). If you also hold out stations, hold out whole grid cells. Never shuffle hours randomly. For an RNN, build windows only inside unbroken stretches of data.
5. Lead 0 is issued on the same day as it's valid, so it's close to a nowcast. Only use it if your prediction task allows it.
6. The baseline to beat is the raw lead-1 forecast: **MAE 1.14 °C**.
