"""Opt-in repeat of the temperature and wind input selection.

Four input sets are compared with the selected architectures, splits, training settings and stopping procedure:
the submitted rain features alone, plus forecast temperature, plus forecast wind, and plus both. Each set is fitted
with five seeds on every validation fold of A, B and C; predictions are averaged over the seeds and each extra set
is compared with rain-only inputs by the rule below, written before the first experiment fit. Afterwards the MLP
of every input set was fitted once on all development dates and scored on the test year.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from dlnn import nets
from dlnn.experiments import configure_cpu, point_arrays, take_rows
from dlnn.optional import frozen_inputs, validation_fit
from dlnn.revision import write_csv
from dlnn.scoring import paired_interval
from dlnn.training import fit_member, fold_data, member_seed

INPUT_SETS = {'rain only': (), '+ temperature': ('temperature',), '+ wind': ('wind',),
              '+ temperature + wind': ('temperature', 'wind')}
FAMILIES = ('MLP', 'SimpleRNN')
MEMBERS = 5
DECISION_RULE = ('Keep an input set only if, with predictions averaged over 5 seeds, validation MAE is lower than '
                 'with rain-only inputs beyond chance at one or more leads (95% calendar-week interval of the paired '
                 'difference below 0), no lead is worse beyond chance, mean MAE over leads 1-7 is lower and mean RMSE '
                 'over leads 1-7 is not higher. Applied separately to each protocol and family; protocol B was named in advance '
                 'as the reported one.')


def _run(function, jobs, workers):
    if workers == 1:
        return pd.concat(map(function, jobs), ignore_index=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.concat(pool.map(function, jobs, chunksize=4), ignore_index=True)


def test_fit(job):
    """One MLP member on all development dates for its median validation epochs, scored once on the test rows."""
    configure_cpu()
    full, splits = frozen_inputs(bool(job['inputs']))
    data, masks = fold_data(full, splits, job['identifier'])
    lead = job['lead']
    values = point_arrays(data, job['family'], lead, weather=job['inputs'])
    model = fit_member(data, masks, job['family'], lead, job['architecture'], job['training'], job['seed'],
                       job['epochs'], values)
    score = masks['score']
    raw = data.loc[score, f'rain_lead{lead}'].to_numpy()
    prediction = np.maximum(0, raw + nets.predict(model, take_rows(values, score)))
    return data.loc[score, ['sample_id', 'day', 'obs_mm']].rename(columns={'obs_mm': 'observed'}).assign(
        raw=raw, predicted=prediction, protocol=job['protocol'], family=job['family'], inputs=job['label'],
        member=job['member'], lead=lead)


def _mae(observed, predicted):
    return float(np.mean(np.abs(observed - predicted)))


def _rmse(observed, predicted):
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def decide(validation):
    """Apply the rule to seed-averaged validation predictions: one row per protocol, family and input set."""
    keys = ['protocol', 'family', 'lead']
    mean = validation.groupby(keys + ['inputs', 'sample_id', 'day', 'observed'], as_index=False).predicted.mean()
    wide = mean.pivot_table(index=keys + ['sample_id', 'day', 'observed'], columns='inputs',
                            values='predicted').reset_index()
    rows = []
    for label in INPUT_SETS:
        by_lead = []
        for (protocol, family, lead), g in wide.groupby(keys):
            row = dict(protocol=protocol, family=family, lead=lead, MAE=_mae(g.observed, g[label]))
            if label != 'rain only':
                interval = paired_interval(g.day, np.abs(g.observed - g[label]) - np.abs(g.observed - g['rain only']))
                row.update(MAE_diff=interval['difference'], low=interval['low_weeks'], high=interval['high_weeks'],
                           RMSE_diff=_rmse(g.observed, g[label]) - _rmse(g.observed, g['rain only']))
            by_lead.append(row)
        for (protocol, family), g in pd.DataFrame(by_lead).groupby(['protocol', 'family']):
            if label == 'rain only':
                rows.append(dict(protocol=protocol, family=family, inputs=label, validation_MAE=round(g.MAE.mean(), 4),
                                 validation_MAE_change=0.0, validation_RMSE_change=0.0, leads_better=0, leads_worse=0,
                                 rule=''))
                continue
            better, worse = int((g.high < 0).sum()), int((g.low > 0).sum())
            keep = better >= 1 and worse == 0 and g.MAE_diff.mean() < 0 and g.RMSE_diff.mean() <= 0
            rows.append(dict(protocol=protocol, family=family, inputs=label, validation_MAE=round(g.MAE.mean(), 4),
                             validation_MAE_change=round(g.MAE_diff.mean(), 4),
                             validation_RMSE_change=round(g.RMSE_diff.mean(), 4), leads_better=better,
                             leads_worse=worse, rule='keep' if keep else 'do not keep'))
    return pd.DataFrame(rows)


def test_by_member(test):
    """Test-year MLP MAE of every input set, lead and seed member (single models, not ensembles)."""
    return test.assign(error=(test.observed - test.predicted).abs()).groupby(
        ['protocol', 'inputs', 'lead', 'member']).error.mean().rename('test_MAE').reset_index()


def test_summary(test):
    """Test-year MLP MAE of each input set: single-model MAE averaged over seeds and leads."""
    per_member = test.groupby(['protocol', 'inputs', 'lead', 'member']).apply(
        lambda g: _mae(g.observed, g.predicted), include_groups=False).rename('MAE').reset_index()
    rows = [dict(protocol=protocol, family='MLP', inputs=label, test_MAE_mean_of_seeds=round(value, 6))
            for label in INPUT_SETS
            for protocol, value in per_member[per_member.inputs.eq(label)].groupby('protocol').MAE.mean().items()]
    table = pd.DataFrame(rows)
    base = table[table.inputs.eq('rain only')].set_index('protocol').test_MAE_mean_of_seeds
    table['change_vs_rain_only_pct'] = (100 * (table.test_MAE_mean_of_seeds / table.protocol.map(base) - 1)).round(2)
    table['note'] = ('single-model test MAE averaged over 5 seeds and leads 1-7; '
                     'scored once per candidate after its validation decision')
    return table


def validation_jobs(config, selection, protocol_ids):
    return [dict(identifier=identifier, protocol=protocol, family=family, label=label, inputs=inputs,
                 architecture=selection['architectures'][protocol][family], training=config['training'],
                 lead=lead, fold=fold, member=member, seed=member_seed(lead, member) + fold, analysis='inputs')
            for protocol, identifier in protocol_ids.items() for label, inputs in INPUT_SETS.items()
            for family in FAMILIES for member in range(MEMBERS) for lead in config['leads'] for fold in range(5)]


def _validation_fit(job):
    return validation_fit(job).assign(inputs=job['label'], member=job['member'])


def rerun_input_selection(config, selection, protocol_ids, output):
    """Repeat the validation comparison (4,200 fits) and the one-time test-year MLP fits (420 fits)."""
    workers = config['compute']['workers']
    for protocol in protocol_ids:
        assert not selection['extreme_policy'][protocol]['exclude_extremes']
    (output / 'input_selection_rule.json').write_text(json.dumps(
        {'rule': DECISION_RULE, 'reported_protocol': 'B', 'input_sets': list(INPUT_SETS)}, indent=2), encoding='utf-8')
    validation = _run(_validation_fit, validation_jobs(config, selection, protocol_ids), workers)
    write_csv(validation, output / 'input_validation_predictions.csv.gz')
    table = decide(validation)
    write_csv(table, output / 'input_selection.csv')

    # Each member's final epochs: the integer median of its five validation-fold best epochs.
    fits = validation.drop_duplicates(['protocol', 'family', 'inputs', 'member', 'lead', 'fold'])
    epochs = fits.groupby(['protocol', 'family', 'inputs', 'member', 'lead']).best_epoch.median().astype(int)
    jobs = [dict(identifier=identifier, protocol=protocol, family='MLP', label=label, inputs=inputs, member=member,
                 lead=lead, seed=member_seed(lead, member), epochs=int(epochs[protocol, 'MLP', label, member, lead]),
                 architecture=selection['architectures'][protocol]['MLP'], training=config['training'])
            for protocol, identifier in protocol_ids.items() for label, inputs in INPUT_SETS.items()
            for member in range(MEMBERS) for lead in config['leads']]
    test = _run(test_fit, jobs, workers)
    write_csv(test, output / 'input_test_predictions.csv.gz')
    summary = test_summary(test)
    write_csv(summary, output / 'input_selection_test.csv')
    write_csv(test_by_member(test), output / 'input_selection_test_by_seed.csv')
    return validation, table, summary
