"""Frozen date masks, model construction and one final horizon fit or prediction."""
import hashlib
import json
from time import perf_counter

import numpy as np

from dlnn import nets
from dlnn.experiments import point_arrays, take_rows
from dlnn.paths import EVIDENCE, PROCESSED, ROOT
from dlnn.revision import sha256


def fold_data(full, splits, identifier, fold=None):
    """Return fitting/scoring data in the historical row order. None means final holdout."""
    dates = splits.loc[splits.config_id.eq(identifier)]
    if fold is None:
        dev = dates.loc[dates.outer_role.isin(['train', 'validation']), 'day'].unique()
        test = dates.loc[dates.outer_role.eq('test'), 'day'].unique()
        assert not set(dev).intersection(test), 'Development/test dates overlap'
        data = full[full.day.isin(np.concatenate([dev, test]))].reset_index(drop=True)
        masks = {'train': data.day.isin(dev).to_numpy(), 'score': data.day.isin(test).to_numpy()}
    else:
        dates = dates.loc[dates.fold.eq(fold)]
        allowed = dates.loc[dates.outer_role.isin(['train', 'validation']), 'day']
        data = full[full.day.isin(allowed)].reset_index(drop=True)
        roles = data[['day']].merge(dates[['day', 'outer_role', 'inner_role']], on='day', validate='many_to_one')
        masks = {'train': roles.outer_role.eq('train').to_numpy(),
                 'inner_fit': roles.inner_role.eq('inner_fit').to_numpy(),
                 'inner_stop': roles.inner_role.eq('inner_stop').to_numpy(),
                 'score': roles.outer_role.eq('validation').to_numpy()}
        assert not ((masks['inner_fit'] | masks['inner_stop']) & ~masks['train']).any()
        assert not (masks['inner_fit'] & masks['inner_stop']).any()
    assert all(mask.any() for mask in masks.values())
    assert not (masks['train'] & masks['score']).any()
    assert not set(data.loc[masks['train'], 'day']).intersection(data.loc[masks['score'], 'day'])
    return data, masks


def build_point(values, family, architecture, training, adapt_normalization=True):
    options = dict(architecture, learning_rate=training['learning_rate'], l2=training['l2'],
                   huber_delta=training['huber_delta'], adapt_normalization=adapt_normalization)
    if family == 'MLP':
        return nets.build_mlp(values, **options)
    return nets.build_rnn(*values, **options)


def read_model_records(selection, protocol_ids, config, manifest):
    """Cross-check the fitting metadata, frozen tuning choices, weights and reference predictions."""
    data_sha = sha256(PROCESSED / 'rain_model.csv.gz')
    split_sha = sha256(PROCESSED / 'split_dates.csv.gz')
    freeze_sha = sha256(EVIDENCE / 'point_selection.json')
    epochs = {(row['protocol'], row['method'], row['lead']): row['epochs'] for row in selection['epochs']}
    assert selection['holdout_scores_accessed'] is False
    assert selection['final_members'] == 1, 'Expected one archived member per horizon'
    records = {}
    for protocol, identifier in protocol_ids.items():
        for family, architecture in selection['architectures'][protocol].items():
            for lead in config['leads']:
                stem = ROOT / 'models' / protocol / family / f'lead{lead}'
                description = stem.with_suffix('.json')
                weights, archive = stem.with_suffix('.weights.h5'), stem.with_suffix('.npz')
                assert sha256(description) == manifest['files'][description.relative_to(ROOT).as_posix()]['sha256']
                meta = json.loads(description.read_text(encoding='utf-8'))
                fit, context = meta['fit'], meta['context']
                method = 'MLP_' + architecture['loss'] if family == 'MLP' else 'RNN'
                assert context['phase'] == 'final' and context['save_weights']
                assert (context['config_id'], context['protocol'], context['family'], context['lead']) == (
                    identifier, protocol, family, lead)
                assert (context['method'], context['fold'], context['repeat'], context['seed']) == (method, 0, 0, 100 * lead)
                assert context['architecture'] == architecture
                assert context['epochs'] == fit['best_epoch'] == epochs[protocol, method, lead]
                assert context['exclude_extremes'] == selection['extreme_policy'][protocol]['exclude_extremes']
                assert context['cutoff'] == config['extreme_cutoff_mm']
                assert all(context['training'][key] == value for key, value in config['training'].items())
                assert context['identity'] == {'data_sha256': data_sha, 'split_sha256': split_sha}
                assert freeze_sha == meta['creation_selection_freeze_sha256']
                assert sha256(weights) == meta['weights_sha256']
                assert sha256(archive) == meta['prediction_sha256']
                records[protocol, family, lead] = meta
    assert len(records) == 42
    return records


def final_prediction(data, masks, record, retrain_to=None):
    """Load original Keras weights, or repeat the exact full-development fit with its frozen epoch count."""
    ctx = record['context']
    family, lead = ctx['family'], ctx['lead']
    protocol = ctx['protocol']
    stem = ROOT / 'models' / protocol / family / f'lead{lead}'
    values = point_arrays(data, family, lead)
    train, score = masks['train'], masks['score']
    if ctx['exclude_extremes']:
        train = train & data.obs_mm.lt(ctx['cutoff']).to_numpy()
    keys = hashlib.sha256('\n'.join(data.sample_id).encode()).hexdigest()
    mask_hashes = {key: hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
                   for key, mask in [('train', train), ('score', score)]}
    assert ctx['sample_ids_sha256'] == keys and ctx['masks'] == mask_hashes, 'Fitting/scoring rows changed'

    import keras

    start = perf_counter()
    keras.backend.clear_session()
    nets.set_seed(ctx['seed'])
    fit_rows, score_rows = take_rows(values, train), take_rows(values, score)
    model = build_point(fit_rows, family, ctx['architecture'], ctx['training'],
                        adapt_normalization=retrain_to is not None)
    if retrain_to is None:
        # The HDF5 weights include the frozen normalization means and variances.
        model.optimizer.build(model.trainable_variables)
        model.load_weights(stem.with_suffix('.weights.h5'))
    else:
        target = (data.obs_mm - data[f'rain_lead{lead}']).to_numpy('float32')
        history = model.fit(fit_rows, target[train], epochs=ctx['epochs'],
                            batch_size=ctx['training']['batch_size'], verbose=0)
        assert np.isfinite(history.history['loss']).all(), 'Training loss must be finite'

    n_params = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    assert record['fit']['trainable_parameters'] == n_params
    residual = nets.predict(model, score_rows)
    amount = np.maximum(0, data.loc[score, f'rain_lead{lead}'].to_numpy() + residual)
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as expected:
        # Conservative tolerances for the original CPU stack, allowing float32 platform rounding.
        tolerance = 1e-4 if retrain_to is None else 1e-3
        np.testing.assert_allclose(residual, expected['residual'], rtol=0, atol=tolerance)
        np.testing.assert_allclose(amount, expected['prediction'], rtol=0, atol=tolerance)
        max_difference = float(np.max(np.abs(amount - expected['prediction'])))
    if retrain_to is not None:
        path = retrain_to / stem.relative_to(ROOT).relative_to('models')
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(path.with_suffix('.weights.h5'))
    return amount, {'protocol': protocol, 'architecture': family, 'lead': lead,
                    'seed': ctx['seed'], 'epochs': ctx['epochs'], 'time_s': perf_counter() - start,
                    'max_abs_forecast_delta_mm': max_difference}