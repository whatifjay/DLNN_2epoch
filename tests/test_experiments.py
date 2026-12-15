import json

import numpy as np
import pandas as pd
import pytest
from test_rain import _tiny_inputs

from dlnn.experiments import point_arrays, point_fold, select_a_predictions
from dlnn.rain import build_rain_table


def test_actual_point_fit_isolation_and_verified_cache(tmp_path, monkeypatch):
    from dlnn import nets
    fc, obs, stations = _tiny_inputs(n_days=12)
    data = build_rain_table(False, fc, obs, stations, revised_calendar=('2025-01-01', '2025-01-12'))
    data['sample_id'] = data.station_code + '|' + data.day.dt.strftime('%Y-%m-%d')
    masks = {'train': data.day.lt('2025-01-09').to_numpy(), 'inner_fit': data.day.lt('2025-01-07').to_numpy(),
        'inner_stop': data.day.between('2025-01-07', '2025-01-08').to_numpy(),
        'score': data.day.ge('2025-01-09').to_numpy()}
    (tmp_path / 'environment.json').write_text('{"purpose":"unit smoke, not scientific results"}', encoding='utf-8')
    training = {'max_epochs': 1, 'patience': 1, 'batch_size': 512, 'learning_rate': .001, 'l2': .0001, 'huber_delta': 5.0}
    actual_build = nets.build_mlp
    received = []
    def observe_builder(x, **kwargs):
        received.append(np.asarray(x).copy())
        return actual_build(x, **kwargs)
    monkeypatch.setattr(nets, 'build_mlp', observe_builder)
    args = (data, masks, 'MLP', 7, {'units': 4, 'layers': 1, 'dropout': 0, 'loss': 'huber'},
            0, training, tmp_path, {'purpose': 'unit smoke'})
    pred, fit, key, reused = point_fold(*args)
    assert not reused and fit['best_epoch'] == 1 and np.isfinite(pred).all()
    arrays = point_arrays(data, 'MLP', 7)
    np.testing.assert_array_equal(received[0], arrays[masks['inner_fit']])
    np.testing.assert_array_equal(received[1], arrays[masks['train']])
    again, _, same_key, reused = point_fold(*args)
    assert reused and key == same_key and len(received) == 2
    np.testing.assert_array_equal(pred, again)
    path = tmp_path / 'fit_cache' / f'{key}.npz'
    path.write_bytes(path.read_bytes() + b'corrupt')
    with pytest.raises(RuntimeError, match='Invalid verified fit cache'):
        point_fold(*args)
    bad = {**masks, 'score': masks['train']}
    with pytest.raises(ValueError, match='isolated'):
        point_fold(data, bad, *args[2:])


def test_validation_selection_requires_all_candidates_and_rejects_holdout():
    dates = pd.date_range('2024-01-01', periods=120)
    frames, counts, representation = [], [], []
    for candidate in range(16):
        identifier = f'A_{candidate:02}'
        for family in ('MLP', 'SimpleRNN'):
            for lead in (1, 3, 7):
                observed = np.where(np.arange(120) % 4 == 0, 5., 0.)
                frames.append(pd.DataFrame({'config_id': identifier, 'protocol': 'A', 'family': family, 'lead': lead,
                    'day': dates, 'sample_id': dates.strftime('%Y-%m-%d'), 'observed': observed, 'raw': observed + 1,
                    'predicted': observed + (.5 if candidate == 0 else .7), 'partition': 'validation',
                    'fold': np.arange(120) % 5}))
        for fold in range(5):
            counts.append({'config_id': identifier, 'train_rows': 96, 'gap_days': 0, 'block_days': 7})
            representation.append({'config_id': identifier, 'partition': 'validation', 'deviation_percentage_points': 0})
    predictions = pd.concat(frames, ignore_index=True)
    config = {'protocol_a': {'relative_tie_tolerance': .01}}
    table, detailed, selected = select_a_predictions(predictions, pd.DataFrame(counts), pd.DataFrame(representation), config)
    assert len(table) == 16 and selected['selected_A'] == 'A_00' and selected['common_population_used']
    assert not selected['holdout_scores_accessed'] and len(detailed) == 16 * 2 * 3 * 3
    contaminated = predictions.copy()
    contaminated.loc[0, 'partition'] = 'test'
    with pytest.raises(ValueError, match='Only validation'):
        select_a_predictions(contaminated, pd.DataFrame(counts), pd.DataFrame(representation), config)
    assert json.dumps(selected)  # all values must be persistable without numpy/object coercion
