"""Every file and folder the project uses, defined in one place.

Import from here instead of writing paths by hand, e.g.
    from dlnn.paths import ECMWF_COMBINED
Paths are absolute, so code works from any working directory (notebooks/, scripts/, tests/).
Requires the editable install (`pip install -e .`), which keeps this file inside the repository.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- data stages ---------------------------------------------------------------------------
DATA = ROOT / 'data'
RAW = DATA / 'raw'              # as downloaded; never edited
INTERIM = DATA / 'interim'      # cleaned / parsed, still one row per station-hour
PROCESSED = DATA / 'processed'  # model-ready features and quality flags
EXTERNAL = DATA / 'external'    # third-party reference data (storm catalogue)

# --- raw inputs ------------------------------------------------------------------------------
SNIRH_RAW = RAW / 'snirh'                       # scripts/download_snirh.py writes here
SNIRH_ALENTEJO = SNIRH_RAW / 'CCDR-ALENTEJO'
OTHER_HISTORICAL = RAW / 'other_historical'
# Owned by extract_open_meteo.py, which resolves its own paths relative to the repository root.
OPEN_METEO_FORECAST = DATA / 'open_meteo' / 'forecast'
# Station catalogues stay at the root because config.json ("station_file") and the extractor use them there.
STATIONS_ALL = ROOT / 'stations_meteorologica.csv'
STATIONS_IN_USE = ROOT / 'stations_meteorologica_in_use.csv'

# --- interim -------------------------------------------------------------------------------
ECMWF_CLEAN_DIR = INTERIM / 'ecmwf_ifs025'
ECMWF_COMBINED = INTERIM / 'ecmwf_ifs025_all_stations.csv.gz'
ECMWF_REPORT = INTERIM / 'ecmwf_ifs025_cleaning_report.json'
SNIRH_HOURLY = INTERIM / 'snirh_hourly.csv.gz'

# --- processed -----------------------------------------------------------------------------
QUALITY_FLAGS = PROCESSED / 'snirh_quality_flags.csv'      # written by notebooks/02_outliers.ipynb
RAIN_DAILY = PROCESSED / 'rain_daily_features.csv.gz'      # written by notebooks/03_forecast_vs_reality.ipynb
RAIN_3H = PROCESSED / 'rain_3h_features.csv.gz'
TEMPERATURE_TABLE = PROCESSED / 'temperature_hourly.csv.gz'  # written by scripts/build_temperature_table.py
RAIN_TABLE = PROCESSED / 'rain_daily_model.csv.gz'           # written by scripts/build_rain_table.py
RAIN_PRED_MLP = PROCESSED / 'rain_predictions_mlp.csv.gz'    # written by notebooks/06_rain_mlp.ipynb
RAIN_PRED_RNN = PROCESSED / 'rain_predictions_rnn.csv.gz'    # written by notebooks/07_rain_rnn.ipynb
RAIN_VAL_MLP = PROCESSED / 'rain_validation_mlp.csv.gz'     # out-of-fold predictions on the training period, notebook 06
RAIN_VAL_RNN = PROCESSED / 'rain_validation_rnn.csv.gz'     # out-of-fold predictions on the training period, notebook 07

# --- external ------------------------------------------------------------------------------
EVENTS = EXTERNAL / 'weather_events.csv'

REPORTS = ROOT / 'reports'
TEMPERATURE_BASELINES = REPORTS / 'temperature_baselines.csv'     # notebooks/appendix/A1_temperature_baselines.ipynb
RAIN_BASELINES = REPORTS / 'rain_baselines.csv'                   # notebooks/05_rain_baselines.ipynb
RAIN_MLP_TUNING = REPORTS / 'rain_mlp_tuning.csv'                 # notebooks/06_rain_mlp.ipynb
RAIN_MLP_SCORES = REPORTS / 'rain_mlp_scores.csv'                 # notebooks/06_rain_mlp.ipynb
RAIN_MLP_SEEDS = REPORTS / 'rain_mlp_seeds.csv'                   # notebooks/06_rain_mlp.ipynb
RAIN_MLP_COMPARISONS = REPORTS / 'rain_mlp_comparisons.csv'       # notebooks/06_rain_mlp.ipynb
RAIN_RNN_TUNING = REPORTS / 'rain_rnn_tuning.csv'                 # notebooks/07_rain_rnn.ipynb
RAIN_RNN_SCORES = REPORTS / 'rain_rnn_scores.csv'                 # notebooks/07_rain_rnn.ipynb
RAIN_RNN_SEEDS = REPORTS / 'rain_rnn_seeds.csv'                   # notebooks/07_rain_rnn.ipynb
DRY_WINDOW_BACKTEST = REPORTS / 'dry_window_backtest.csv'         # notebooks/08_dry_window_backtest.ipynb
RAIN_TEMP_SCORES = REPORTS / 'rain_temperature_scores.csv'        # notebooks/09_temperature_inputs.ipynb
RAIN_TEMP_COMPARISONS = REPORTS / 'rain_temperature_comparisons.csv'  # notebooks/09_temperature_inputs.ipynb
ROBUSTNESS = REPORTS / 'robustness.csv'                            # notebooks/10_robustness.ipynb
RAIN_QUANTILE_SCORES = REPORTS / 'rain_quantile_scores.csv'      # notebooks/11_quantile_mlp.ipynb
RAIN_PRED_QUANTILE = PROCESSED / 'rain_predictions_quantile.csv.gz'  # test-year quantiles, notebooks/11_quantile_mlp.ipynb
RAIN_VAL_QUANTILE = PROCESSED / 'rain_validation_quantile.csv.gz'  # out-of-fold P(>= 1 mm), P(>= 5 mm), notebook 11


def revision_paths(run_id):
    """Isolated outputs; historical constants above keep their original meaning."""
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):
        raise ValueError('run_id must contain only letters, digits, underscores or hyphens')
    return REPORTS / 'revised' / run_id, PROCESSED / 'revised' / run_id
