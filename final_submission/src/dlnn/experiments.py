"""Shared predictor arrays, paired rainfall metrics and the original A selection rule."""
import os

import numpy as np
import pandas as pd

from dlnn.features import rain_class
from dlnn.rain import amount_scores, category_scores, model_inputs, run_sequence, static_inputs
from dlnn.weather import WEATHER_GROUPS, extra_inputs


def configure_cpu():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '2')


def point_arrays(data, family, lead, weather=False):
    """Model inputs. weather=True adds the forecast temperature and wind inputs used by the final models, and a
    tuple such as ('wind',) adds only those groups (input selection). The default keeps the rain-only inputs of
    the historical tuning and robustness experiments."""
    groups = WEATHER_GROUPS if weather is True else tuple(weather or ())
    extra = [extra_inputs(data, lead, groups)] if groups else []
    if family == 'MLP':
        return pd.concat([model_inputs(data, lead), *extra], axis=1).to_numpy('float32')
    if family == 'SimpleRNN':
        return [run_sequence(data, lead).astype('float32'),
                pd.concat([static_inputs(data, lead), *extra], axis=1).to_numpy('float32')]
    raise ValueError(f'Unsupported point family: {family}')


def take_rows(values, mask):
    return [v[mask] for v in values] if isinstance(values, list) else values[mask]


def score_breakdown(frame, prediction='predicted'):
    """Agreed amount/class metrics on the same rows, including explicit dry/wet support."""
    rows = []
    for stratum, mask in [('overall', np.ones(len(frame), dtype=bool)),
                           ('dry', frame.observed.to_numpy() < 1), ('wet', frame.observed.to_numpy() >= 1)]:
        part = frame.loc[mask]
        support = len(part)
        part = part[np.isfinite(part.observed) & np.isfinite(part[prediction]) & np.isfinite(part.raw)]
        if not len(part):
            rows.append({'stratum': stratum, 'days': 0, 'MAE': np.nan, 'RMSE': np.nan,
                         'mean error (obs - fc)': np.nan, 'rainfall_ratio': np.nan,
                         'excluded_nonfinite_pairs': support, 'reason': 'no finite paired rows'})
            continue
        values = amount_scores(part.observed, part[prediction])
        raw = amount_scores(part.observed, part.raw)
        values.update(stratum=stratum, rainfall_ratio=float(part[prediction].sum() / part.observed.sum())
                      if part.observed.sum() else np.nan,
                      raw_MAE=raw['MAE'], raw_RMSE=raw['RMSE'],
                      relative_MAE=values['MAE'] / raw['MAE'] if raw['MAE'] else np.nan,
                      relative_RMSE=values['RMSE'] / raw['RMSE'] if raw['RMSE'] else np.nan)
        values['MAE_skill_percent'] = 100 * (1 - values['relative_MAE'])
        values['legacy_composite'] = .5 * (values['relative_MAE'] + values['relative_RMSE'])
        values.update(category_scores(rain_class(part.observed), rain_class(part[prediction])))
        undefined = [key for key, value in values.items() if isinstance(value, (float, np.floating)) and np.isnan(value)]
        values['undefined_metrics'] = ', '.join(undefined)
        values['reason'] = 'zero denominator or absent event/class support for listed metrics' if undefined else ''
        values['excluded_nonfinite_pairs'] = support - len(part)
        rows.append(values)
    return pd.DataFrame(rows)


def select_a_predictions(predictions, counts, representation, config):
    """No test rows are accepted by this selection boundary."""
    if not predictions.partition.eq('validation').all():
        raise ValueError('Only validation predictions may enter selection')
    a = predictions[predictions.protocol.eq('A')]
    identifiers = sorted(a.config_id.unique())
    if len(identifiers) != 16:
        raise ValueError('All16 A candidates are required for selection')
    populations = [set(a.loc[a.config_id.eq(c), 'sample_id']) for c in identifiers]
    common = set.intersection(*populations)
    reference_dev_rows = max(map(len, populations))
    common_dates = a.loc[a.sample_id.isin(common), 'day'].nunique()
    sufficient = common_dates >= 100 and len(common) >= .5 * min(map(len, populations))
    rows, detailed = [], []
    for identifier in identifiers:
        part = a[a.config_id.eq(identifier)]
        if sufficient:
            part = part[part.sample_id.isin(common)]
        scores, wet_scores, fold_dispersion = [], [], []
        for (family, lead), group in part.groupby(['family', 'lead']):
            result = score_breakdown(group)
            result['config_id'], result['family'], result['lead'] = identifier, family, lead
            detailed.append(result)
            scores.append(result[result.stratum.eq('overall')].iloc[0])
            wet_scores.append(result[result.stratum.eq('wet')].iloc[0])
            fold_ratios = []
            for _, scored_fold in group.groupby('fold'):
                raw_mae = np.abs(scored_fold.observed - scored_fold.raw).mean()
                fold_ratios.append(np.abs(scored_fold.observed - scored_fold.predicted).mean() / raw_mae
                                   if raw_mae else np.nan)
            fold_dispersion.append(float(np.std(fold_ratios, ddof=1)))
        candidate = counts[counts.config_id.eq(identifier)]
        rep = representation[representation.config_id.eq(identifier) & representation.partition.eq('validation')]
        rows.append({'config_id': identifier, 'mean_relative_MAE': float(np.mean([s.relative_MAE for s in scores])),
            'legacy_composite': float(np.mean([s.legacy_composite for s in scores])), 'scored_rows_per_model': len(part) // 6,
            'mean_wet_relative_MAE': float(np.mean([s.relative_MAE for s in wet_scores])),
            'mean_wet_relative_RMSE': float(np.mean([s.relative_RMSE for s in wet_scores])),
            'mean_fold_relative_MAE_std': float(np.mean(fold_dispersion)),
            'common_dates': int(part.day.nunique()), 'gap_days': int(candidate.gap_days.iloc[0]),
            'block_days': int(candidate.block_days.iloc[0]),
            'fitting_row_loss': 1 - float(candidate.train_rows.mean() / reference_dev_rows),
            'representation_mean_absolute_deviation': float(rep.deviation_percentage_points.abs().mean())})
    table = pd.DataFrame(rows)
    best = table.mean_relative_MAE.min()
    ties = table[table.mean_relative_MAE <= best * (1 + config['protocol_a']['relative_tie_tolerance'])]
    winner = ties.sort_values(['fitting_row_loss', 'gap_days', 'representation_mean_absolute_deviation', 'config_id'],
                              ascending=[True, False, True, True], kind='stable').iloc[0]
    freeze = {'selected_A': winner.config_id, 'objective': 'mean validation MAE/rawMAE across2 architectures x leads1/3/7',
        'minimum_relative_MAE': float(best), 'selected_relative_MAE': float(winner.mean_relative_MAE),
        'practical_tie_tolerance': config['protocol_a']['relative_tie_tolerance'], 'practical_ties': list(ties.config_id),
        'matched_common_rows': len(common), 'matched_common_dates': int(common_dates), 'common_population_used': bool(sufficient),
        'fitting_row_loss_reference_population': reference_dev_rows,
        'common_population_rule': '>=100dates and >=50percent of smallest candidate OOF population, fixed pretraining',
        'controls': ['B_expanding', 'C_month'], 'holdout_scores_accessed': False,
        'tie_rule': 'lower fitting-row loss, stronger gap, lower representation deviation, stable configID',
        'wet_results': 'see screen_matched_metrics.csv; no wet deterioration is hidden',
        'negative_results': 'Candidate selection optimizes mean MAE; RMSE/wet/class skill may differ and remain reported.'}
    return table, pd.concat(detailed, ignore_index=True), freeze
