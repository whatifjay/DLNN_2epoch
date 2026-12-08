"""Parse the raw SNIRH exports into data/interim/snirh_hourly.csv.gz (see dlnn.snirh)."""
from dlnn.snirh import run

if __name__ == '__main__':
    run()
