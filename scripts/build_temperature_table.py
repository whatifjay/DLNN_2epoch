"""Build data/processed/temperature_hourly.csv.gz, the model table for temperature correction (see dlnn.temperature)."""
from dlnn.temperature import run

if __name__ == '__main__':
    run()
