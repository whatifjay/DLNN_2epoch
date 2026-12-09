"""Build data/processed/rain_daily_model.csv.gz, the model table for daily rain correction (see dlnn.rain)."""
from dlnn.rain import run

if __name__ == '__main__':
    run()
