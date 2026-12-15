# Observation quality review before S01

Reviewed 2026-12-15. This is a read-only review of the historical decisions and their evidence; it does not change source data, the historical flag CSV, or station eligibility. It does not complete the S01 execution gate.

Sources: `data/processed/snirh_quality_flags.csv` (all 60 rows), notebook `02_outliers.ipynb` (all narrative, relevant code and stored tables), `data/external/weather_events.csv`, station coordinates/catalogues, and read-only checks of the supplied SNIRH interim observations. Notebook tables are historical evidence, not newly executed revised results. Distances below use the notebook's approximate local-distance calculation. Neighbour totals use the same reported hours as the suspect station and the existing coverage criteria; rounding can differ from full calendar-month totals.

## Proposed reviewed decisions

**Retain the existing severities, with explicit evidence and uncertainty labels. No existing precipitation exclusion is supported by forecast disagreement alone.** All 44 precipitation exclude records require independent station discrepancies; eight are individual-day records nested inside the three over-reading months. All 11 existing review records retain their measurements. No additional exclusion is justified by this review.

The original descriptions call the dead-gauge periods "confirmed", but no maintenance report, instrument diagnostic or nonempty SNIRH precipitation sensor flag is available. The reviewed label should be **inferred gauge fault / data-quality exclusion supported by observations**, with the mechanism unconfirmed. Strong spatial and temporal evidence supports retaining these operational exclusions; this must not be described as instrument-maintenance confirmation. The two northern February 2026 cases have weaker spatial replication and need the explicit limitation below.

All excluded hours, including zero-valued hours during a suspected outage, must remain **non-imputable**. Ordinary missing observations and invalid/excluded hours must be separate masks. Review flags do not make a station ineligible automatically. Forecast values may be recorded as supporting context but are not the sole exclusion evidence.

### Dead or blocked gauge months: all 33 records

The numeric evidence is the original notebook's same-hour comparison, in mm. `min` is the minimum neighbour total, not a meteorological lower bound. Every listed row keeps `exclude`; the seven mixed-neighbour cases receive the additional independent review in the next table.

| Station | Month | Station | Neighbour median / min | Neighbours | Reviewed decision |
|---|---|---:|---:|---:|---|
| 16L/01UG Montalvão | 2026-02 | 0.7 | 108.4 / 0.6 | 2 | Exclude; limited spatial replication, temporal evidence |
| 17L/02UG Vale do Peso | 2025-04 | 1.6 | 99.8 / 92.9 | 2 | Exclude; both neighbours strongly wet |
| 17L/02UG Vale do Peso | 2025-05 | 0.0 | 32.4 / 25.1 | 3 | Exclude; persistent zeros, all neighbours wet |
| 17L/02UG Vale do Peso | 2026-05 | 0.0 | 24.5 / 21.0 | 3 | Exclude; persistent zeros, all neighbours wet |
| 17L/03UG Alpalhão | 2024-03 | 13.6 | 162.2 / 140.4 | 5 | Exclude; all five strongly wet |
| 17L/03UG Alpalhão | 2024-11 | 0.2 | 47.8 / 24.0 | 5 | Exclude; near-zero, all five wet |
| 17M/01G Castelo de Vide | 2025-12 | 8.9 | 96.6 / 69.7 | 2 | Exclude; both neighbours strongly wet |
| 17M/01G Castelo de Vide | 2026-01 | 2.3 | 95.2 / 17.8 | 2 | Exclude; consecutive suppressed month |
| 17M/01G Castelo de Vide | 2026-02 | 0.5 | 106.0 / 0.7 | 2 | Exclude; continuing fault pattern, limited spatial replication |
| 19J/04C Barragem do Maranhão | 2026-05 | 2.7 | 27.3 / 24.5 | 5 | Exclude; all five wet, approximately 10% of median |
| 19K/01UG Seda | 2025-10 | 1.5 | 36.4 / 31.9 | 4 | Exclude; all four wet |
| 21G/01UG Vendas Novas | 2024-02 | 4.2 | 61.7 / 34.0 | 5 | Exclude this month; inactive status alone remains review |
| 21J/02UG Arraiolos | 2025-10 | 1.2 | 33.0 / 23.5 | 5 | Exclude; all five wet |
| 21K/01UG Azaruja | 2024-06 | 0.2 | 28.0 / 24.4 | 5 | Exclude; all five wet, forecast not required |
| 21K/01UG Azaruja | 2025-10 | 0.6 | 23.2 / 0.9 | 5 | Exclude; four independent unflagged wet neighbours |
| 21K/03UG Vale Pereiro | 2026-01 | 9.6 | 129.6 / 110.2 | 5 | Exclude; all five strongly wet |
| 21K/03UG Vale Pereiro | 2026-02 | 0.2 | 155.6 / 133.0 | 5 | Exclude; near-zero, all five strongly wet |
| 21K/03UG Vale Pereiro | 2026-03 | 0.0 | 19.4 / 14.7 | 5 | Exclude; persistent zeros, all five wet |
| 22G/01UG São Martinho de Casebres | 2024-04 | 2.2 | 24.7 / 16.6 | 5 | Exclude; all five wet |
| 22G/01UG São Martinho de Casebres | 2024-11 | 0.6 | 26.7 / 21.8 | 5 | Exclude; all five wet |
| 22G/01UG São Martinho de Casebres | 2025-04 | 0.4 | 31.6 / 2.5 | 5 | Exclude; four independent unflagged wet neighbours |
| 22H/01UG Montemor-o-Novo | 2026-03 | 0.0 | 27.9 / 25.5 | 5 | Exclude; all five wet over reported hours |
| 22H/02UG Santiago do Escoural | 2025-04 | 2.4 | 49.8 / 0.3 | 5 | Exclude; four independent unflagged wet neighbours |
| 23F/01UG Montevil | 2026-05 | 3.5 | 44.3 / 34.8 | 2 | Exclude; both neighbours strongly wet |
| 23K/01UG São Manços | 2025-12 | 1.2 | 56.6 / 47.5 | 5 | Exclude; all five wet over reported hours |
| 24H/01UG Torrão | 2024-11 | 1.9 | 33.4 / 24.7 | 5 | Exclude; all five wet |
| 24I/03C Barragem de Odivelas | 2025-04 | 0.0 | 54.4 / 31.6 | 5 | Exclude; observations alone support decision; outside forecast catalogue |
| 24K/02UG Vidigueira | 2024-11 | 0.8 | 62.8 / 49.8 | 5 | Exclude; all five wet |
| 26J/01UG Trindade | 2025-02 | 2.3 | 31.3 / 14.9 | 5 | Exclude; all five wet |
| 26M/01C Herdade de Valada | 2025-04 | 0.4 | 69.5 / 60.7 | 3 | Exclude; observations alone support decision; outside forecast catalogue |
| 28G/01C Barragem de Mira | 2025-11 | 10.9 | 118.3 / 86.4 | 2 | Exclude; both neighbours strongly wet |
| 29G/01UG Sabóia | 2025-10 | 0.0 | 17.6 / 4.0 | 4 | Exclude; zero all month, three unflagged neighbours exceed 10 mm |
| 29G/01UG Sabóia | 2025-11 | 0.0 | 74.9 / 4.1 | 2 | Exclude; persistent zero period and independent 145.6 mm nearby |

### Independent review of the seven mixed-neighbour cases

The original minimum alone understates support when that minimum belongs to another independently flagged gauge. These checks do not use forecast amounts to establish disagreement.

| Suspect station/month | Independent observation evidence | Assessment |
|---|---|---|
| Montalvão, 2026-02 | Vale do Peso, 28.9 km: 216.3 mm over the same 672 hours. The other neighbour, Castelo de Vide, 20.7 km: 0.6 mm, itself within an excluded period. Montalvão totals: Dec 2025 69.7; Jan 2026 17.8; Feb 0.7; Mar 0.0; Apr 20.2 mm. Vale do Peso: 123.5, 172.6, 216.3, 31.8, 21.5 mm respectively. | Retain inferred-fault exclusion: abrupt suppression through two months followed by recovery, supported by an independent wet gauge. **Only one usable unflagged nearby comparator; residual spatial uncertainty must be disclosed.** No maintenance confirmation. |
| Castelo de Vide, 2026-02 | Vale do Peso, 18.3 km: 211.3 mm over the same 567 reported hours. Montalvão, 20.7 km: 0.7 mm, itself flagged. Castelo de Vide already has strongly supported suppressed Dec/Jan months, then only 0.5 mm in Feb and 0.1 mm over 311 reported March hours. | Retain inferred continuation of supported Dec/Jan fault pattern. **One usable unflagged comparator in Feb; residual spatial uncertainty.** |
| Azaruja, 2025-10 | Vale Pereiro 5.1 km: 32.9; Divor 12.6 km: 23.2; São Manços 27.0 km: 13.2; Pavia 29.9 km: 33.8 mm. The low 0.9 mm neighbour is Arraiolos, 21.1 km, independently excluded. Azaruja: 0.6 mm over 520 hours. | Retain exclusion. Four wet unflagged comparators establish the discrepancy without the forecast. |
| São Martinho de Casebres, 2025-04 | Moinhola 12.5 km: 88.9; Pego do Altar 14.3 km: 31.6; Montevil 17.6 km: 40.5; Comporta 29.8 km: 27.8 mm. The low 2.5 mm comparator is Santiago do Escoural, independently excluded. Suspect total: 0.4 mm. | Retain exclusion. Four unflagged nearby observations corroborate suppression. |
| Santiago do Escoural, 2025-04 | Alcáçovas 16.8 km: 49.8; Pego do Altar 23.9 km: 20.8; Viana do Alentejo 27.4 km: 83.5; Divor 27.7 km: 109.8 mm. The low 0.3 mm comparator is São Martinho de Casebres, independently excluded. Suspect total: 2.4 mm over 680 hours. | Retain exclusion. Four unflagged nearby observations corroborate suppression. |
| Sabóia, 2025-10 | Mira 5.0 km: 4.0; Relíquias 23.7 km: 11.3; São Barnabé 32.5 km: 28.8; Cercal 37.6 km: 23.8 mm. Sabóia reports zero through all 744 hours and then all 424 reported November hours. | Retain exclusion. Several independent wet comparators and persistent zeros support an inferred fault. The nearest gauge was much drier, so avoid claiming spatial certainty. |
| Sabóia, 2025-11 | São Barnabé 32.5 km: 145.6 mm over the same 424 hours. Mira 5.0 km: 4.1 mm, itself independently excluded in November. Zero reporting continues from October before Sabóia stops reporting. | Retain continuation of October inferred failure; one usable wet neighbour in November. Mechanism unconfirmed and spatial replication limited. |

The event catalogue places Leonardo/Marta and other named storms in February 2026, Alice/Benjamin in October 2025, Claudia in November 2025, and Nuria/Olivier in April 2025. These are regional context only; approximate event windows do not prove rain at a particular gauge. They were not used to erase contrary station observations.

### Over-reading months and eight nested individual-day records

Retain the three existing monthly exclusions and their eight individual-day records as inferred over-reading faults, based on repeated station anomalies plus independent observations. Avoid asserting that cleaning/flushing definitely caused them: the notebook offers this only as a plausible explanation.

| Station/month | Existing independent evidence | Decision |
|---|---|---|
| Sousel 2024-02 | Monthly 505.2 mm versus five-neighbour median 54.0. On Feb 13/15: 205.1/188.2 mm versus wettest other station 3.2/13.6. | Keep month exclusion and two day records. |
| Évora-Monte 2024-03 | Monthly 871.3 mm versus five-neighbour median 110.3. Six extreme isolated days Mar 16/17/18/21/22/23: 71.6/45.3/32.0/106.0/222.3/151.9 mm; corresponding wettest other station 0.9/1.1/1.1/2.8/0.8/0.5. Repeated isolated behaviour supports gauge anomaly rather than one local storm. | Keep month exclusion and six day records. |
| Évora-Monte 2024-04 | Monthly 163.2 mm versus five-neighbour median 24.0, continuing the March anomaly; the other months return close to the network's annual scale. | Keep month exclusion; evidence is inferential, not maintenance-confirmed. |

Monthly and individual exclusions overlap: report unique removed hours, not the sum of their interval lengths. Monthly flags use their existing timestamp boundaries (00:00 through month-end 23:00). Since observations are end-of-hour, this may invalidate the preceding rain day as well as days inside the month; do not silently relabel or shift the original intervals.

### All retained review records

| Existing review record | Reviewed decision and reason |
|---|---|
| Castelo de Vide, 2024-10-09 rain day, 195 mm | Keep observed extreme and review flag. Sixteen-hour continuous rain coincides with Kirk context and the station's hill setting. Beirã at about 8 km had 11 mm and São Julião about 20 mm, so over-counting remains possible but unresolved. Forecast disagreement cannot resolve it. |
| Degolados 2024-06 | Keep/review: 0.4 mm, neighbour median 33.9 but minimum 7.4; local convective variation remains possible. |
| Estremoz 2024-06 | Keep/review: 0.9 mm, median 28.0, minimum 6.9; no independent confirmation of instrument failure. |
| Vale Pereiro 2026-04 | Keep/review: 4.1 mm, median 32.2, minimum 9.8; outside the stricter <=10% condition and follows excluded months. Do not extend the outage automatically. |
| Barragem de Odivelas 2026-02 | Keep/review: 25.2 mm, median 205.4, minimum 191.7; substantial under-reading is suspicious, but the original condition did not establish the <=10% exclusion. Outside forecast catalogue. |
| Vidigueira 2024-10 | Keep/review: 8.2 mm, median 75.3, minimum 69.7; suspicious but original exclusion criterion not met. |
| Santa Iria 2024-06 | Keep/review: 0.1 mm, median 17.8, minimum 0.0; a genuinely dry nearby station makes the issue unresolved. |
| Vendas Novas / Santiago Maior: catalogue SUSPENSA | Keep readings with review status; status alone does not establish that each supplied observation is invalid. Vendas Novas' separate independently supported Feb 2024 gauge exclusion remains applicable. |
| Algodôr / São João dos Caldeireiros: catalogue DESATIVADA | Keep supplied readings with review status; absent later data is missingness, not zero rain or automatically invalid historical measurements. |

Additional non-excluding notes from source review: Azaruja Sep 2025 has only 0.6 mm despite 9.8 mm at Vale Pereiro, 10.5 at Divor and 20.5 at Pavia; Montalvão Mar 2026 reports zero versus 31.8 at Vale do Peso while the other close gauge is unreliable. These are suspicious continuations, but this review proposes **retaining/flagging**, not extending exclusion intervals automatically. They may be carried into the reviewed decision log as unresolved issues.

### Five temperature exclusions

Preserve all five historical temperature exclusions and results. Moinhola 2024-01-24 09:00/10:00/11:00 records 49.2/49.1/38.9 °C between 4.8 and normal winter values; this is a strong corruption pattern, and outside the revised rain-day calendar. Montargil 2025-05-05 14:00 (7.1 °C between 18.9/20.2) and Vale do Gaio 2024-07-10 09:00 (9.6 °C between 20.8/22.9) are isolated abrupt reversals. These are independent temporal sensor-glitch evidence, not exclusions solely because the forecast missed. Temperature is unused in revised models and is not a station eligibility rule. Keep large multi-station/coastal temperature residuals and plausible flat/drizzle runs as originally documented.

## Candidate and near-threshold station review

These are pre-imputation counts on the fixed 970-day calendar after original QC. They are audit context and must be recomputed by the S01/S02 pipeline; they are not final eligibility decisions.

| Station | Complete days | Existing quality issues affecting eligibility | Reviewed action |
|---|---:|---|---|
| Azinheira Barros 25G/01UG | 970 | No precipitation flag | Keep; no identified exclusion evidence. Genuine 59.9 mm extreme Feb 4 2026 retained. |
| Castro Verde 27I/01G | 970 | No precipitation flag | Keep; no identified exclusion evidence. |
| Moinhola 22F/03C | 970 | Historical temperature errors only | Keep rain; temperature does not eliminate station. |
| Reguengos 23L/01G | 958 | No precipitation flag | Keep valid hours; missing hours remain missing pending approved dry fill. |
| Relíquias 27G/01G | 955 | No precipitation flag | Keep valid hours; genuine 53.8 mm extreme Feb 4 2026 retained. |
| Montevil 23F/01UG | 938 | May 2026 gauge suppression | Keep exclusion; two unflagged wet comparators support it. Genuine 52.6 mm Oct 15 2024 retained. |
| Vila Viçosa 21M/01UG | 912 | No precipitation flag | Keep valid hours; coverage alone decides eligibility after approved fill. |
| Azaruja 21K/01UG | 907 | Jun 2024 and Oct 2025 exclusions; Sep 2025 unresolved low rain | Keep both supported exclusions; retain Sep values with issue flag. |
| Vale do Peso 17L/02UG | 876 | Apr/May 2025 and May 2026 exclusions | Keep all three strong independent-observation exclusions; do not impute these outage hours. |
| Pavia 20I/01G | 853 | No precipitation flag | Do not invent a fault or exclude for non-rain variables; inspect ordinary missing-hour recovery under S02 only. |
| Barragem do Maranhão 19J/04C | 840 | May 2026 suppression (raw complete days 872) | Keep supported exclusion; all five nearby stations recorded at least 24.5 mm. |
| Barragem do Divor 21J/03C | 822 | No precipitation flag | No new exclusion. May 2026 has only 133 reported hours; missingness alone is not instrument-error evidence. |
| São Barnabé 29I/01UG | 800 | Large Nov 2025 total previously examined and kept | Keep 150.2 mm monthly total: neighbouring orography differs and Claudia is documented. Large rainfall is not invalid because it is spatially unusual. |
| Castelo de Vide 17M/01G | 792 | Dec 2025–Feb 2026 suppressed months; Oct 2024 extreme review (raw complete days 870) | Preserve supported outage exclusions and retain unresolved 195 mm extreme. Do not remove the whole station for a flagged event. |
| Montalvão 16L/01UG | 776 | Feb 2026 inferred fault; Mar 2026 unresolved continuation | Preserve Feb with explicit limited comparator caveat; retain/flag March. |

The candidate population has no negative rainfall values or nonempty precipitation sensor flags in the inspected common period. That absence is not evidence that every remaining measurement is correct. Station selection is retrospective availability selection, not a geographic generalization guarantee. Preserve each review decision and its evidence alongside the final coverage/imputation outputs.

## Implementation implications

1. Copy the original 60 decisions into the versioned reviewed decision table with evidence source, classification, decision, interval and unique removed-hour counts. Retain the original CSV at the historical baseline.
2. Record uncertainty accurately: no maintenance-confirmed precipitation malfunction is available; accepted exclusions are inferred from independent observations and temporal patterns. No forecast-only precipitation exclusions were found, so no severity change is required on that basis.
3. Keep all existing review readings, the documented São Barnabé extreme, and genuine selected-station extremes. Do not use the 50 mm experimental category to remove observations.
4. Keep invalid/outage masks immutable through all 24 imputation candidates. Report model outcomes separately for observed-only and imputed days, and keep historical QC-on/off robustness as descriptive sensitivity after model freeze.
