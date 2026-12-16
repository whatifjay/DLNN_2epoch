"""Same-row amount and event scores, and the original deterministic farm rules."""
import numpy as np
import pandas as pd

from dlnn.bootstrap import DayBootstrap, interval
from dlnn.experiments import score_breakdown
from dlnn.rain import amount_baselines, linear_residual, model_inputs, season, seeps, seeps_climate

BASELINES = ['ECMWF', 'Seasonal bias', 'Linear', 'Linear + revisions']
METHODS = BASELINES + ['MLP', 'SimpleRNN']


def baseline_amounts(data, lead, train):
    amounts = amount_baselines(data, lead, train)
    result = dict(zip(BASELINES[:3], amounts.values(), strict=True))
    raw = result['ECMWF']
    result['Linear + revisions'] = np.maximum(0, raw + linear_residual(model_inputs(data, lead), data.obs_mm - raw, train))
    return result


def score_frame(data, mask, protocol, fold, lead, amounts, climate):
    """One row per shared station-day/lead, with all methods and training-only climate."""
    part = data.loc[mask, ['sample_id', 'station_code', 'day', 'obs_mm', 'rain_stratum']].copy()
    part = part.rename(columns={'obs_mm': 'observed'})
    part['protocol'], part['fold'], part['lead'] = protocol, fold, lead
    part['partition'] = 'test' if fold == -1 else 'validation'
    climate_keys = pd.MultiIndex.from_arrays([part.station_code.to_numpy(), season(part.day)])
    support = climate.reindex(climate_keys)
    part['p1'], part['t2'] = support.p1.to_numpy(), support.t2.to_numpy()
    for method, prediction in amounts.items():
        part[method] = prediction
    return part.reset_index(drop=True)


def fit_climate(data, train):
    fit = data.loc[train]
    return seeps_climate(fit.station_code, season(fit.day), fit.obs_mm)


def score_by_lead(frame):
    """Metrics use the same observed station-days for every method in each protocol/lead."""
    assert not frame.duplicated(['protocol', 'partition', 'sample_id', 'lead']).any()
    assert np.isfinite(frame[['observed', *METHODS]].to_numpy()).all()
    rows = []
    for (protocol, partition, lead), block in frame.groupby(['protocol', 'partition', 'lead']):
        for method in METHODS:
            part = block.rename(columns={method: 'predicted'})
            part = part.assign(raw=block['ECMWF'])
            breakdown = score_breakdown(part)
            # [1,10), [10,20), [20,50), [50,infinity), as in the original amount analysis.
            extra = []
            for label in ('light', 'heavy', 'very_heavy', 'extreme'):
                score = score_breakdown(part.loc[part.rain_stratum.eq(label)]).iloc[[0]].copy()
                extra.append(score.assign(stratum=label))
            scores = pd.concat([breakdown, *extra], ignore_index=True)
            values = seeps(part.observed, part.predicted, part.p1, part.t2)
            eligible = np.isfinite(values)
            overall = scores.stratum.eq('overall')
            scores.loc[overall, 'SEEPS'] = values[eligible].mean() if eligible.any() else np.nan
            scores.loc[overall, 'seeps_rows'] = eligible.sum()
            rows.append(scores.assign(protocol=protocol, partition=partition, lead=lead, method=method))
    return pd.concat(rows, ignore_index=True)


def plan_n_driest(score, n, seed=0):
    score = np.asarray(score, float)
    if not np.isfinite(score).all() or not 0 <= n <= len(score):
        raise ValueError('Ranking requires finite scores and a valid planned count')
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), score))
    accepted = np.zeros(len(score), bool)
    accepted[order[:n]] = True
    return accepted


def window_rows(frame):
    """One common-issue window: lead 1 at D, lead 2 at D+1, lead 3 at D+2."""
    keys = ['protocol', 'partition', 'fold', 'station_code', 'day']
    base = frame[frame.lead.eq(1)].copy().reset_index(drop=True)
    if base.duplicated(keys).any():
        raise ValueError('Duplicate agriculture keys')
    result = base.copy()
    for offset in (1, 2):
        following = frame[frame.lead.eq(offset + 1)].copy()
        following['day'] -= pd.Timedelta(days=offset)
        result = result.merge(following, on=keys, suffixes=('', f'_d{offset}'), validate='one_to_one', how='inner')
    return result, dict(candidate_starts=len(base), evaluated_windows=len(result),
                        unavailable_windows=len(base) - len(result))


def paired_interval(days, values, total=False):
    """Original paired block interval over populated days and calendar weeks."""
    days, values = np.asarray(days), np.asarray(values, float)
    valid = np.isfinite(values)
    days, values = days[valid], values[valid]
    result = {'rows': len(values), 'difference': float(values.sum() if total else values.mean()) if len(values) else np.nan}
    for label, block in (('days', 1), ('weeks', 7)):
        dates = days.astype('datetime64[D]').astype('int64')
        count = len(np.unique((dates - dates.min()) // block)) if len(dates) else 0
        result[f'blocks_{label}'] = count
        lo, hi = np.nan, np.nan
        if count >= 2:
            boot = DayBootstrap(days, block_days=block)
            _, draws = boot.total(values) if total else boot.mean(values)
            lo, hi = interval(draws)
        result.update({f'low_{label}': float(lo), f'high_{label}': float(hi)})
    return result