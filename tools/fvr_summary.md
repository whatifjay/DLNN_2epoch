## 6. Summary

**Temperature: the forecast is good and gets steadily worse with lead.**
- With correct alignment (observation T ↔ forecast T−1), lead-1 MAE is **1.14 °C** (bias +0.32 °C, correlation 0.977), rising to 2.26 °C at lead 7. This is the baseline a model must beat. The earlier unaligned comparison gave 1.28 °C and overstated the daily-cycle bias.
- On heatwave days the forecast's daily maximum is about **0.6 °C too low**: the forecast underestimates extremes, as is typical.

**Rain: right more often than not, but too wet, especially in storms.**
- Daily wet/dry (≥ 1 mm) is forecast well: 88% of wet days caught, ETS 0.58. Skill drops with intensity: for ≥ 20 mm days the hit rate is 43%, and 70% of the forecast ≥ 20 mm days don't happen.
- At 3-hour resolution, skill is much lower (ETS 0.34 for any rain, 0.11 for ≥ 7.5 mm). The forecast knows roughly *which day*, much less *which 3 hours*.
- The forecast predicts each category too often (frequency bias 1.2–1.4). In **17 of the 19 storms** that brought ≥ 20 mm per station to the Alentejo, the 1-day-ahead forecast had more rain than was observed. One possible contributor besides the model: rain gauges catch less rain in strong wind.
- Very heavy days are often under-classed: of the observed very-heavy days, 41% were forecast as only "heavy" and 16% as "light".

**Storms (2024–2026).**
- The wettest event in the Alentejo was **Storm Leonardo** (4–7 Feb 2026, ~66 mm per station), followed by Claudia (Nov 2025), Nelson (Mar 2024) and Joseph (Jan 2026).
- **Storm Kristin**, which devastated Leiria on 28 Jan 2026, brought ~34 mm per station to the Alentejo in two days. It was mainly a wind storm, and it sits inside the Jan–Feb 2026 storm train (Ingrid, Joseph, Kristin, Leonardo, Marta, Nils, Oriana) that made February 2026 the wettest in 47 years.
- Storm windows are a minority of days but carry most of the rain error: daily MAE is 2.5 mm in storm windows vs 0.85 mm on other days.

**Caveats.**
- Most storm windows are approximate (naming date to +3 days), and some overlap, so neighbouring storms can share days.
- After 2025, rain results rest on the ~20–35 stations still reporting, mostly the telemetry ones.

**For the model.**
- `rain_features.py` defines the categories once. `data/clean/rain_daily_features.csv.gz` and `rain_3h_features.csv.gz` contain the amounts, classes and 0/1 dummies for the observation (target) and every lead (inputs), plus `named_storm` / `heatwave` flags.
- Use the event flags for evaluation, or as inputs only if they're known at forecast time (naming or warning date). Otherwise they leak the future.
- A sensible first rain target is the daily class (4-way classification) or daily wet/dry. Hourly rain amounts are not a good first target.
