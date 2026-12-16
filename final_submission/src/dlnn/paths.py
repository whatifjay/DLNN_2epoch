"""Paths anchored to the submission directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
PROCESSED = DATA / 'processed'
EVIDENCE = ROOT / 'evidence'
SNIRH_RAW = DATA / 'raw' / 'snirh'
SNIRH_ALENTEJO = SNIRH_RAW / 'CCDR-ALENTEJO'
OPEN_METEO_FORECAST = DATA / 'open_meteo' / 'forecast'
STATIONS_ALL = ROOT / 'stations_meteorologica.csv'
STATIONS_IN_USE = ROOT / 'stations_meteorologica_in_use.csv'
QUALITY_FLAGS = PROCESSED / 'snirh_quality_flags.csv'
