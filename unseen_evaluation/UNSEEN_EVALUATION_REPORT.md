# AgroRain independent evaluation status

**Status: stopped at SNIRH acquisition.** The original observation endpoint failed before returning a station listing or CSV. A comparison of predicted and observed rainfall could not be calculated.

## Periods and coverage

| Item | Result |
| --- | --- |
| Latest target checked in the historical and revised model datasets and revised point-test output | 29 September 2026 |
| Requested independent target period, inclusive | 30 September–15 December 2026, 77 UTC dates |
| ECMWF archive request, including lead-7 context | 23 September–15 December 2026 |
| ECMWF archived timestamps returned | 23 September 00:00–15 December 23:00 UTC, 2,016 per station |
| ECMWF complete target-day range across all leads and cells | 30 September–14 December 2026, with gaps described below |
| SNIRH period available at the source | Unknown. None of the recorded attempts received a response, and no observation CSV was downloaded. |
| Effective common evaluation period | None. No station-date has both acquired inputs and an acquired SNIRH target. |

## ECMWF acquisition

The existing `ensure_forecast` entry point from the isolated, unchanged copy of `extract_open_meteo.py` acquired `ecmwf_ifs025` from Open-Meteo Previous Runs. Its normal request, response validation, quota accounting, and raw and checkpoint saving were used. Nine selected station requests succeeded. Metadata and checksums confirmed the eight historical grid cells. Both stations assigned to the shared cell returned identical precipitation series. The saved source fields provide the original day offsets. The archive describes these as valid-time offsets, so the dates do not certify the exact issue timestamp of a single run.

Complete days require 24 finite, nonnegative hourly precipitation values for the end-of-hour UTC day. The last requested target date would require the supporting forecast timestamp at 16 December 00:00 UTC. That timestamp is outside the acquired window. Other gaps are included in [the station-by-lead coverage CSV](forecast_coverage.csv).

| Lead (days) | Minimum complete target days per station | Maximum complete target days per station |
| ---: | ---: | ---: |
| 1 | 72 | 76 |
| 2 | 75 | 76 |
| 3 | 75 | 76 |
| 4 | 75 | 76 |
| 5 | 74 | 76 |
| 6 | 75 | 76 |
| 7 | 74 | 76 |

[Forecast acquisition log](logs/ecmwf.log). Raw API responses, request proofs, and checkpoints are under `raw/ecmwf/ecmwf_ifs025/`.

## SNIRH blocker

The isolated [SNIRH downloader](acquisition/download_snirh.py) kept the original HTTP and validation code. The original acquisition dates are recorded as comments. The active dates were 30 September–15 December 2026. A local subset of the original station catalogue restricted the request to the nine selected stations, and the output path was redirected to `raw/snirh/`.

The two initial attempts stopped on the opening `GET https://snirh.apambiente.pt/index.php?idMain=2&idItem=1`, before a session or any station export could be requested.

- [Initial log](logs/snirh.log). `RemoteDisconnected('Remote end closed connection without response')`.
- [Retry log](logs/snirh_retry.log). `ConnectTimeoutError` with `Connection to snirh.apambiente.pt timed out. (connect timeout=30)`.

Six subsequent manual PowerShell runs on 16 December stopped at the same opening request. Five timed out and one ended when the remote connection closed. The manual logs are in `logs/snirh_manual_*.log`. No run acquired a CSV. The failure also occurred in the local terminal, and its cause remains undetermined.

An attempt was made to contact SNIRH to report the access problem and ask for help restoring the site. No response or restoration has been confirmed in the project record.

SNIRH publication delay, actual observation coverage, and dry/rainy counts could not be determined. The 42 saved point models had already passed a read-only reload check against the original cached residuals. No unseen-sample inference, calibration, training, scoring, or model ranking was run. All results and models from the original project were preserved.

## Resuming acquisition

From the repository root in PowerShell, run the isolated downloader once access to SNIRH is restored. The timestamp keeps each attempt in a separate log.

```powershell
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
& .\.venv\Scripts\python.exe -B -u .\unseen_evaluation\acquisition\download_snirh.py 2>&1 |
    Tee-Object -FilePath ".\unseen_evaluation\logs\snirh_manual_$runStamp.log"
```

Native exports produced by the isolated downloader from an environment that can reach SNIRH can also be used. The archived forecast files can be reused after their checksums and coordinates are verified. Evaluating 15 December also requires the closing 00:00 UTC hour on 16 December in both sources.
