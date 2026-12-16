"""Verify accepted provisional outputs and export report tables/figure; never fit models."""

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd
from run_final import verify_only

from dlnn.paths import ROOT, revision_paths
from dlnn.revision import sha256
from dlnn.training import atomic_json, s06_outputs, stamp

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

METHODS = {'A0 raw forecast': 'Raw', 'A2 linear regression on the residual': 'Linear A2',
           'MLP': 'MLP', 'RNN': 'SimpleRNN'}
COLORS = ['#666666', '#e08b26', '#2166ac', '#8e44ad']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/agro_rain_final.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    verification = verify_only(config)
    reports, processed = revision_paths(config['run_id'])
    out, _ = s06_outputs(config, reports, processed)
    destination = reports / 'handover'
    destination.mkdir(exist_ok=True)
    sources = [out / f'point_{partition}_scores.csv' for partition in ('validation', 'test')]
    sources += [reports / 'A_screening.csv', out / 'probabilistic_scores.csv']
    point = pd.concat([pd.read_csv(path) for path in sources[:2]], ignore_index=True)
    point = point[point.method.isin(METHODS) & point.repeat.eq(0)]
    point.to_csv(destination / 'point_scores.csv', index=False)
    pd.read_csv(sources[2]).to_csv(destination / 'A_screening.csv', index=False)
    pd.read_csv(sources[3]).to_csv(destination / 'probabilistic_scores.csv', index=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, constrained_layout=True)
    for column, protocol in enumerate(('A', 'B', 'C')):
        rows = point[point.protocol.eq(protocol) & point.partition.eq('test') & point.stratum.eq('overall')]
        for (method, label), color in zip(METHODS.items(), COLORS):
            line = rows[rows.method.eq(method)].sort_values('lead')
            axes[0, column].plot(line.lead, line.MAE, marker='o', label=label, color=color, markersize=3)
            axes[1, column].plot(line.lead, line.rainfall_ratio, marker='o', color=color, markersize=3)
        axes[0, column].set_title(f'{protocol}: {int(rows.days.iloc[0]):,} station-days per lead')
        axes[1, column].axhline(1, color='black', linewidth=.8, linestyle='--')
        for axis in axes[:, column]:
            axis.grid(alpha=.2)
            axis.set_xticks(range(1, 8))
        axes[1, column].set_xlabel('Lead (days)')
    axes[0, 0].set_ylabel('MAE (mm/day)')
    axes[1, 0].set_ylabel('Predicted / observed total rain')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('Provisional test results: lower average error can coincide with too little rain\n'
                 'Compare methods within each protocol; A and B/C use different test populations', fontsize=11)
    for suffix in ('png', 'svg'):
        fig.savefig(destination / f'point_test_tradeoff.{suffix}', dpi=160)
    plt.close(fig)
    svg = destination / 'point_test_tradeoff.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines()) + '\n',
                   encoding='utf-8')
    files = sorted(path for path in destination.iterdir() if path.is_file())
    atomic_json(reports / 'S08_exports.json', dict(
        generated_utc=stamp(), status='provisional_exports', full_scientific_acceptance=False,
        verification=verification, source_hashes={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
        artifacts={p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        limits=['Saved scores only; no training, inference, new notebook or scientific rerun.',
                'NaN and reason columns retained; no new model selection from test results.']))
    print(f'Exported verified provisional tables and figure to {destination.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
