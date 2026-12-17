"""Write evidence/input_selection_test.csv: test-year MLP MAE for the four input sets.

Each value is single-model test MAE averaged over 5 seeds and leads 1-7, from the per-seed files that
tempexp/testyear.py and windexp.py/combexp.py wrote. Each candidate was scored once, after its validation decision.

Usage, from the final_submission folder:
    python scripts/wind_seeds/summarise_test.py outputs/temperature_seeds outputs/wind_seeds
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from dlnn.revision import write_csv  # noqa: E402


def main(temperature_dir, wind_dir):
    temperature = pd.read_csv(Path(temperature_dir) / 'test_mae_per_seed.csv')
    wind = pd.read_csv(Path(wind_dir) / 'experiment/wind_test_mae_per_seed.csv')
    combined = pd.read_csv(Path(wind_dir) / 'combined/wind_test_mae_per_seed.csv')
    sources = [('rain only', temperature[temperature.config.eq('MLP_rain')], 'MAE'),
               ('+ temperature', temperature[temperature.config.eq('MLP_temp')], 'MAE'),
               ('+ wind', wind, 'wind'),
               ('+ temperature + wind', combined, 'wind')]
    rows = [dict(protocol=protocol, family='MLP', inputs=label, test_MAE_mean_of_seeds=round(value, 6))
            for label, frame, column in sources
            for protocol, value in frame.groupby('protocol')[column].mean().items()]
    table = pd.DataFrame(rows)
    base = table[table.inputs.eq('rain only')].set_index('protocol').test_MAE_mean_of_seeds
    table['change_vs_rain_only_pct'] = (100 * (table.test_MAE_mean_of_seeds / table.protocol.map(base) - 1)).round(2)
    table['note'] = ('single-model test MAE averaged over 5 seeds and leads 1-7; '
                     'scored once per candidate after its validation decision')
    write_csv(table, ROOT / 'evidence/input_selection_test.csv')
    print(table.pivot_table(index='inputs', columns='protocol', values='change_vs_rain_only_pct', sort=False))


if __name__ == '__main__':
    main(*sys.argv[1:3])
