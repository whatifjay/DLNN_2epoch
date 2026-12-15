"""Record the actual revision environment and probe the original networks on development data.

This is S00 evidence, not a revised modelling experiment or a final test evaluation.
Run with the isolated interpreter: .venv/Scripts/python scripts/preflight_final.py.
"""
import importlib.metadata
import json
import os
import platform
import time

import numpy as np

from dlnn.nets import build_mlp, build_rnn, fit_early_stopping, predict, set_seed
from dlnn.paths import ROOT
from dlnn.rain import load_rain_table, model_inputs, run_sequence, static_inputs


def main():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    import tensorflow as tf

    output = ROOT / 'reports/revised/20261215_final'
    output.mkdir(parents=True, exist_ok=True)
    versions = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    environment = {
        'python': platform.python_version(), 'platform': platform.system(),
        'machine': platform.machine(), 'logical_cpus': os.cpu_count(),
        'tensorflow_devices': [d.device_type for d in tf.config.list_physical_devices()],
        'versions': dict(sorted(versions.items(), key=lambda p: p[0].lower())),
        'threads': {'intra': 2, 'inter': 1, 'omp': 2},
    }
    (output / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n', encoding='utf-8')
    # Historical development rows only: this validates the environment without exposing test scores.
    data = load_rain_table().query("split == 'train'").copy()
    x, static, seq = model_inputs(data, 1), static_inputs(data, 1), run_sequence(data, 1)
    valid = (np.isfinite(x).all(axis=1) & np.isfinite(static).all(axis=1)
             & np.isfinite(seq).all(axis=(1, 2)) & np.isfinite(data.obs_mm))
    data = data.loc[valid].iloc[:2000]
    x, static, seq = model_inputs(data, 1), static_inputs(data, 1), run_sequence(data, 1)
    target = data.obs_mm.to_numpy() - data.rain_lead1.to_numpy()
    cut = 1500
    probes = {}
    for family in ('MLP', 'SimpleRNN'):
        set_seed(0)
        start = time.perf_counter()
        if family == 'MLP':
            model = build_mlp(x.iloc[:cut], units=32, layers=2, dropout=0.2, loss='huber')
            train, val = x.iloc[:cut], x.iloc[cut:]
        else:
            model = build_rnn(seq[:cut], static.iloc[:cut], units=16, dense=32, dropout=0)
            train, val = [seq[:cut], static.iloc[:cut]], [seq[cut:], static.iloc[cut:]]
        epoch, history = fit_early_stopping(model, train, target[:cut], val, target[cut:],
                                          max_epochs=3, patience=2, return_history=True)
        pred = predict(model, val)
        if len(pred) != len(data) - cut or not np.isfinite(pred).all():
            raise RuntimeError(f'{family} smoke fit did not produce finite predictions')
        probes[family] = {
            'rows_fit': cut, 'rows_probe': len(pred), 'epochs_run': len(history['loss']),
            'best_epoch': epoch, 'seconds_including_build': time.perf_counter() - start,
            'finite_predictions': True, 'history': history,
            'purpose': 'environment smoke fit only, historical development rows; no model selection',
        }
        print(f'{family}: {probes[family]["seconds_including_build"]:.3f}s for 3 epochs; finite predictions', flush=True)
    (output / 'neural_smoke.json').write_text(json.dumps(probes, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
