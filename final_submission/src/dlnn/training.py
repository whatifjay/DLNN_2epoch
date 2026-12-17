"""Frozen date masks, model construction and the five-member final ensembles."""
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


def member_seed(lead, member):
    """Final seed of ensemble member 0..4; member 0 is the original single-model seed 100 x lead."""
    return 100 * lead + 10000 * member


def _hash_rows(data, masks):
    keys = hashlib.sha256('\n'.join(data.sample_id).encode()).hexdigest()
    return keys, {key: hashlib.sha256(np.packbits(mask).tobytes()).hexdigest() for key, mask in masks.items()}


def fit_member(data, masks, family, lead, architecture, training, seed, epochs, values=None):
    """Fit one member on all development rows, with freshly fitted normalisation, for a frozen epoch count."""
    import keras

    if values is None:
        values = point_arrays(data, family, lead, weather=True)
    train = masks['train']
    target = (data.obs_mm - data[f'rain_lead{lead}']).to_numpy('float32')
    keras.backend.clear_session()
    nets.set_seed(seed)
    model = build_point(take_rows(values, train), family, architecture, training)
    history = model.fit(take_rows(values, train), target[train], epochs=epochs,
                        batch_size=training['batch_size'], verbose=0)
    assert np.isfinite(history.history['loss']).all(), 'Training loss must be finite'
    return model


def read_model_records(final, protocol_ids, config, manifest):
    """Cross-check each ensemble's metadata against the frozen final-model record, data, weights and predictions."""
    identity = {name: sha256(PROCESSED / name) for name in ('rain_model.csv.gz', 'wind_daily.csv.gz', 'split_dates.csv.gz')}
    assert final['members'] == len(final['seeds_by_member']) == 5
    records = {}
    for protocol, identifier in protocol_ids.items():
        for family in ('MLP', 'SimpleRNN'):
            for lead in config['leads']:
                stem = ROOT / 'models' / protocol / family / f'lead{lead}'
                description = stem.with_suffix('.json')
                assert sha256(description) == manifest['files'][description.relative_to(ROOT).as_posix()]['sha256']
                meta = json.loads(description.read_text(encoding='utf-8'))
                ctx = meta['context']
                assert (ctx['config_id'], ctx['protocol'], ctx['family'], ctx['lead']) == (identifier, protocol, family, lead)
                assert ctx['inputs'] == final['inputs'] and ctx['architecture'] == final['architectures'][protocol][family]
                assert all(ctx['training'][key] == value for key, value in config['training'].items())
                assert ctx['identity'] == identity, 'Model data changed'
                epochs = final['epochs'][protocol][family][str(lead)]
                assert [m['epochs'] for m in ctx['members']] == epochs
                assert [m['seed'] for m in ctx['members']] == [member_seed(lead, i) for i in range(final['members'])]
                for member in ctx['members']:
                    assert sha256(stem.parent / member['weights']) == member['weights_sha256']
                assert sha256(stem.with_suffix('.npz')) == meta['prediction_sha256']
                records[protocol, family, lead] = meta
    assert len(records) == len(protocol_ids) * 2 * len(config['leads'])
    return records


def final_prediction(data, masks, record, retrain_to=None):
    """Average the five archived members (or refit them with their frozen seeds and epochs) on the held-out rows.

    Each member's corrected amount is floored at zero and the five amounts are averaged. Loading checks the
    archived residuals to 1e-4 mm/day. Refitting reports its difference from the archive instead of failing:
    TensorFlow training results differ slightly between processors."""
    ctx = record['context']
    family, lead, protocol = ctx['family'], ctx['lead'], ctx['protocol']
    stem = ROOT / 'models' / protocol / family / f'lead{lead}'
    keys, hashes = _hash_rows(data, {'train': masks['train'], 'score': masks['score']})
    assert ctx['sample_ids_sha256'] == keys and ctx['masks'] == hashes, 'Fitting/scoring rows changed'
    values = point_arrays(data, family, lead, weather=True)
    train, score = masks['train'], masks['score']
    raw = data.loc[score, f'rain_lead{lead}'].to_numpy()

    import keras

    start = perf_counter()
    residuals = []
    for member in ctx['members']:
        if retrain_to is None:
            keras.backend.clear_session()
            nets.set_seed(member['seed'])
            model = build_point(take_rows(values, train), family, ctx['architecture'], ctx['training'],
                                adapt_normalization=False)
            # The HDF5 weights include the frozen normalisation means and variances.
            model.optimizer.build(model.trainable_variables)
            model.load_weights(stem.parent / member['weights'])
        else:
            model = fit_member(data, masks, family, lead, ctx['architecture'], ctx['training'],
                               member['seed'], member['epochs'], values)
            path = retrain_to / protocol / family / member['weights']
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save_weights(path)
        residuals.append(nets.predict(model, take_rows(values, score)))
    n_params = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    assert record['fit']['trainable_parameters'] == n_params
    residuals = np.stack(residuals)
    amount = np.maximum(0, raw + residuals).mean(axis=0)
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as expected:
        max_difference = float(np.max(np.abs(amount - expected['prediction'])))
        if retrain_to is None:
            np.testing.assert_allclose(residuals, expected['residuals'], rtol=0, atol=1e-4)
            np.testing.assert_allclose(amount, expected['prediction'], rtol=0, atol=1e-4)
    return amount, {'protocol': protocol, 'architecture': family, 'lead': lead, 'members': len(residuals),
                    'time_s': perf_counter() - start, 'max_abs_forecast_delta_mm': max_difference}
