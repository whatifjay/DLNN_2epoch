"""Opt-in repeats of the executed protocol screen and point-model loss/LR robustness checks."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from dlnn import nets
from dlnn.experiments import configure_cpu, point_arrays, select_a_predictions, take_rows
from dlnn.paths import PROCESSED
from dlnn.rain import amount_scores
from dlnn.revision import write_csv
from dlnn.scoring import paired_interval
from dlnn.training import build_point, fold_data
from dlnn.weather import attach_wind


@lru_cache(maxsize=2)
def frozen_inputs(weather=False):
    data = pd.read_csv(PROCESSED / 'rain_model.csv.gz', parse_dates=['day'], low_memory=False)
    if weather:
        data = attach_wind(data, pd.read_csv(PROCESSED / 'wind_daily.csv.gz', parse_dates=['day']))
    return data, pd.read_csv(PROCESSED / 'split_dates.csv.gz', parse_dates=['day'])


def validation_fit(job):
    """Original internal probe and fresh refit, with the original optional LR trajectory. An 'inputs' entry adds
    weather input groups (input selection); without it the inputs are the original rain-only ones."""
    configure_cpu()
    import keras

    inputs = tuple(job.get('inputs', ()))
    full, splits = frozen_inputs(bool(inputs))
    data, masks = fold_data(full, splits, job['identifier'], job['fold'])
    family, lead, training = job['family'], job['lead'], job['training']
    raw = data[f'rain_lead{lead}']
    # Preserve the numeric order of the original screening and robustness paths.
    if job['analysis'] == 'screen':
        target = data.obs_mm.to_numpy('float32') - raw.to_numpy('float32')
    else:
        target = (data.obs_mm - raw).to_numpy('float32')
    if job.get('exclude_extremes'):
        for label in ('train', 'inner_fit'):
            masks[label] = masks[label] & data.obs_mm.lt(job['cutoff']).to_numpy()
    values = point_arrays(data, family, lead, weather=inputs)

    def build(mask):
        return build_point(take_rows(values, mask), family, job['architecture'], training)

    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    probe = build(masks['inner_fit'])
    schedule = job['analysis'] == 'ReduceLROnPlateau'
    rates = []
    optimizer = probe.optimizer
    callbacks = ([
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5),
        keras.callbacks.LambdaCallback(on_epoch_begin=lambda epoch, logs:
                                       rates.append(float(optimizer.learning_rate.numpy()))),
    ] if schedule else [])
    best = nets.fit_early_stopping(
        probe, take_rows(values, masks['inner_fit']), target[masks['inner_fit']],
        take_rows(values, masks['inner_stop']), target[masks['inner_stop']],
        max_epochs=training['max_epochs'], patience=training['patience'], batch_size=training['batch_size'],
        extra_callbacks=callbacks)
    del probe
    keras.backend.clear_session()
    nets.set_seed(job['seed'])
    refit = build(masks['train'])
    replay = [keras.callbacks.LearningRateScheduler(lambda e: rates[e])] if schedule else []
    history = refit.fit(take_rows(values, masks['train']), target[masks['train']], epochs=best,
                        batch_size=training['batch_size'], verbose=0, callbacks=replay)
    assert np.isfinite(history.history['loss']).all()
    score = masks['score']
    prediction = np.maximum(0, raw[score].to_numpy() + nets.predict(refit, take_rows(values, score)))
    assert np.isfinite(prediction).all()
    return data.loc[score, ['sample_id', 'day', 'obs_mm']].rename(columns={'obs_mm': 'observed'}).assign(
        raw=raw[score].to_numpy(), predicted=prediction, config_id=job['identifier'], protocol=job['protocol'],
        family=family, lead=lead, fold=job['fold'], partition='validation', analysis=job['analysis'],
        seed=job['seed'], best_epoch=best)


def repeat_jobs(jobs, workers):
    if workers == 1:
        return pd.concat(map(validation_fit, jobs), ignore_index=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.concat(pool.map(validation_fit, jobs), ignore_index=True)


def rerun_tuning(config, output):
    """Repeat the 16 A candidates and the B/C controls at leads 1, 3 and 7."""
    full, splits = frozen_inputs()
    jobs, counts, representation = [], [], []
    for (identifier, protocol, fold), part in splits.groupby(['config_id', 'protocol', 'fold']):
        val = full[full.day.isin(part.loc[part.outer_role.eq('validation'), 'day'])]
        train_rows = full.day.isin(part.loc[part.outer_role.eq('train'), 'day']).sum()
        if protocol == 'A':
            counts.append(dict(config_id=identifier, train_rows=train_rows,
                               block_days=int(identifier[3:5]), gap_days=int(identifier[-2:])))
            for ref, actual in ((full.day.dt.year, val.day.dt.year), (full.day.dt.month, val.day.dt.month),
                                (full.day.dt.day_of_week, val.day.dt.day_of_week), (full.station_code, val.station_code)):
                ref_share = ref.value_counts(normalize=True)
                actual_share = actual.value_counts(normalize=True).reindex(ref_share.index, fill_value=0)
                representation.extend(dict(config_id=identifier, partition='validation',
                                           deviation_percentage_points=100 * delta)
                                      for delta in actual_share - ref_share)
        for family, architecture in config['screen_architectures'].items():
            for lead in config['screening_leads']:
                jobs.append(dict(identifier=identifier, protocol=protocol, lead=lead, fold=fold,
                                 family=family, architecture=architecture, training=config['training'],
                                 seed=config['seed'] + fold, analysis='screen'))
    oof = repeat_jobs(jobs, config['compute']['workers'])
    ranking, _, choice = select_a_predictions(oof, pd.DataFrame(counts), pd.DataFrame(representation), config)
    write_csv(ranking.sort_values('mean_relative_MAE'), output / 'A_screening.csv')
    oof['absolute_error'] = (oof.observed - oof.predicted).abs()
    oof['raw_absolute_error'] = (oof.observed - oof.raw).abs()
    screened = oof.groupby(['protocol', 'config_id', 'family', 'lead'], as_index=False)[
        ['absolute_error', 'raw_absolute_error']].sum()
    screened['relative_MAE'] = screened.absolute_error / screened.raw_absolute_error
    write_csv(screened, output / 'screened_candidates.csv')
    return choice['selected_A']


def rerun_robustness(config, selection, protocol_ids, scored_validation, output):
    """Original MLP loss sweep and scheduled Adam check on the three screening leads."""
    jobs = []
    losses = [('Huber delta1', 'huber', 1.), ('Huber delta2', 'huber', 2.), ('Huber delta10', 'huber', 10.),
              ('squared error', 'mse', 5.), ('pinball median', 'quantile', 5.),
              ('ReduceLROnPlateau', 'huber', 5.)]
    for protocol, identifier in protocol_ids.items():
        for label, loss, delta in losses:
            for lead in config['screening_leads']:
                for fold in range(5):
                    jobs.append(dict(identifier=identifier, protocol=protocol, lead=lead, fold=fold, family='MLP',
                                     architecture=dict(selection['architectures'][protocol]['MLP'], loss=loss),
                                     training=dict(config['training'], huber_delta=delta),
                                     seed=100 * lead + fold, analysis=label, cutoff=config['extreme_cutoff_mm'],
                                     exclude_extremes=selection['extreme_policy'][protocol]['exclude_extremes']))
    fixed = scored_validation.loc[scored_validation.lead.isin(config['screening_leads']),
                                  ['protocol', 'lead', 'fold', 'day', 'sample_id', 'observed', 'ECMWF', 'MLP']]
    fixed = fixed.rename(columns={'ECMWF': 'raw', 'MLP': 'predicted'}).assign(analysis='Huber delta5')
    fitted = pd.concat([repeat_jobs(jobs, config['compute']['workers']), fixed], ignore_index=True)
    rows = []
    for (protocol, analysis, lead), part in fitted.groupby(['protocol', 'analysis', 'lead']):
        scores = amount_scores(part.observed, part.predicted)
        raw_scores = amount_scores(part.observed, part.raw)
        error = (part.observed - part.predicted).abs()
        rows.append(dict(protocol=protocol, analysis=analysis, lead=lead, **scores,
                         criterion=.5 * (scores['MAE'] / raw_scores['MAE'] + scores['RMSE'] / raw_scores['RMSE']),
                         rainfall_ratio=part.predicted.sum() / part.observed.sum(),
                         dry_MAE=error[part.observed.lt(1)].mean(), wet_MAE=error[part.observed.ge(1)].mean()))
    write_csv(pd.DataFrame(rows), output / 'robustness_loss_sweep.csv')
    scheduled = fitted[fitted.analysis.eq('ReduceLROnPlateau')]
    keys = ['protocol', 'lead', 'fold', 'sample_id']
    pairs = scheduled.merge(fixed[keys + ['predicted']], on=keys, suffixes=('', '_fixed'), validate='one_to_one')
    rows = []
    for (protocol, lead), part in pairs.groupby(['protocol', 'lead']):
        difference = (part.observed - part.predicted).abs() - (part.observed - part.predicted_fixed).abs()
        rows.append(dict(protocol=protocol, lead=lead, **paired_interval(part.day, difference)))
    write_csv(pd.DataFrame(rows), output / 'robustness_schedule.csv')