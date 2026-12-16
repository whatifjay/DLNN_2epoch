"""Month-blocked cross-validation inside the training period.

Whole calendar months are assigned to folds in turn (month 1 -> fold 0, month 2 -> fold 1, ...), so every
fold mixes seasons and no single season decides the validation score. Training rows within `gap_days`
of any validation day are dropped from that fold's training set: inputs include forecasts issued up to
7 days earlier and weather persists for days, so neighbouring days would leak into validation.
"""
import numpy as np
import pandas as pd


def month_folds(days, n_folds=5, gap_days=8):
    """List of (train_mask, val_mask) boolean arrays, one pair per fold, for the given row dates."""
    days = pd.to_datetime(pd.Series(days)).dt.normalize().to_numpy()
    months = pd.DatetimeIndex(days).year * 12 + pd.DatetimeIndex(days).month
    first = months.min()
    fold_of_row = (months - first) % n_folds
    folds = []
    gap = np.timedelta64(gap_days, 'D')
    for f in range(n_folds):
        val = fold_of_row == f
        val_days = np.unique(days[val])
        pos = np.searchsorted(val_days, days)
        after = val_days[np.minimum(pos, len(val_days) - 1)]
        before = val_days[np.maximum(pos - 1, 0)]
        near = (np.abs(after - days) <= gap) | (np.abs(days - before) <= gap)
        folds.append((~val & ~near, val))
    return folds


def date_calendar(days):
    """Unique sorted target dates; station rows never get separate assignments."""
    return pd.DatetimeIndex(pd.to_datetime(days)).normalize().unique().sort_values()


def far_from_dates(days, held_out, gap_days):
    """True only beyond the inclusive original <=gap embargo, using actual calendar distance."""
    days, held_out = date_calendar(days), date_calendar(held_out)
    if not len(held_out):
        return np.ones(len(days), dtype=bool)
    if gap_days < 0:
        raise ValueError('gap_days must be nonnegative')
    d, h = days.to_numpy(dtype='datetime64[D]'), held_out.to_numpy(dtype='datetime64[D]')
    position = np.searchsorted(h, d)
    before, after = h[np.maximum(position - 1, 0)], h[np.minimum(position, len(h) - 1)]
    return np.minimum(np.abs(d - before), np.abs(after - d)) > np.timedelta64(gap_days, 'D')


def calendar_blocks(days, block_days):
    """Contiguous whole-day blocks, cut at every calendar gap; retain short residual blocks."""
    if block_days < 1:
        raise ValueError('block_days must be positive')
    dates = date_calendar(days)
    cuts = np.flatnonzero(np.diff(dates.to_numpy(dtype='datetime64[D]')) != np.timedelta64(1, 'D')) + 1
    blocks = []
    for segment in np.split(np.arange(len(dates)), cuts):
        blocks.extend(dates[segment[i:i + block_days]] for i in range(0, len(segment), block_days))
    return blocks


def representation_vectors(days, availability=None):
    """Calendar and station-availability marginals only: no rainfall amounts or model errors."""
    days = date_calendar(days)
    families = [days.year.to_numpy()[:, None] == np.unique(days.year),
                days.month.to_numpy()[:, None] == np.arange(1, 13),
                days.day_of_week.to_numpy()[:, None] == np.arange(7)]
    if availability is not None:
        values = availability.reindex(days).fillna(0).to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Station availability must be finite nonnegative counts')
        families.append(values)
    widths = [v.shape[1] for v in families]
    return np.column_stack(families).astype(float), np.cumsum([0, *widths])


def _balance_error(counts, target, boundaries):
    error = ((counts - target) / np.maximum(target, 1)) ** 2
    return sum(error[a:b].mean() for a, b in zip(boundaries[:-1], boundaries[1:]))


def fixed_block_holdout(days, availability=None, fraction=0.15, block_days=28, seed=0):
    """One fixed outer holdout, greedily balancing approved marginals before training."""
    days = date_calendar(days)
    if not 0 < fraction < 1:
        raise ValueError('fraction must lie strictly between zero and one')
    vectors, boundaries = representation_vectors(days, availability)
    target_n = int(np.ceil(len(days) * fraction))
    target, counts = vectors.sum(axis=0) * fraction, np.zeros(vectors.shape[1])
    blocks, selected = calendar_blocks(days, block_days), pd.DatetimeIndex([])
    rng = np.random.default_rng(seed)
    remaining = list(rng.permutation(len(blocks)))
    while len(selected) < target_n:
        needed = min(block_days, target_n - len(selected))
        candidates = [(i, blocks[i][:needed]) for i in remaining if len(blocks[i]) >= needed]
        if not candidates:
            raise ValueError('Cannot allocate the requested contiguous holdout blocks')
        def loss(item):
            positions = days.get_indexer(item[1])
            return _balance_error(counts + vectors[positions].sum(axis=0), target, boundaries)
        chosen, chunk = min(candidates, key=loss)
        selected = selected.append(chunk)
        counts += vectors[days.get_indexer(chunk)].sum(axis=0)
        remaining.remove(chosen)
    return selected.sort_values()


def stratified_block_folds(days, test_days, block_days=7, gap_days=8, n_folds=5, availability=None, seed=0):
    """A: fixed outer test; balanced whole-block validation; whole-date inner/outer embargoes."""
    days, test_days = date_calendar(days), date_calendar(test_days)
    dev = days.difference(test_days)
    dev = dev[far_from_dates(dev, test_days, gap_days)]
    vectors, boundaries = representation_vectors(dev, availability)
    blocks = calendar_blocks(dev, block_days)
    if len(blocks) < n_folds:
        raise ValueError('Too few development blocks for all folds')
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(len(blocks)), key=lambda i: -len(blocks[i]))
    folds, totals = [[] for _ in range(n_folds)], np.zeros((n_folds, vectors.shape[1]))
    target = vectors.sum(axis=0) / n_folds
    for index in order:
        contribution = vectors[dev.get_indexer(blocks[index])].sum(axis=0)
        scores = []
        for fold in rng.permutation(n_folds):
            delta = (_balance_error(totals[fold] + contribution, target, boundaries)
                     - _balance_error(totals[fold], target, boundaries))
            # Size is an approved balance objective alongside the four marginals.
            size_before = sum(len(b) for b in folds[fold])
            delta += ((size_before + len(blocks[index])) / max(len(dev) / n_folds, 1) - 1) ** 2
            delta -= (size_before / max(len(dev) / n_folds, 1) - 1) ** 2
            scores.append((delta, fold))
        fold = min(scores, key=lambda x: x[0])[1]
        folds[fold].append(blocks[index])
        totals[fold] += contribution
    result = []
    for blocks_in_fold in folds:
        val = date_calendar(np.concatenate([b.to_numpy() for b in blocks_in_fold]))
        train = dev.difference(val)
        train = train[far_from_dates(train, val, gap_days)]
        result.append((train, val))
    return dev, result


def expanding_folds(days, initial_months=12, n_folds=5, gap_days=8):
    """B: the initial calendar fitting window precedes the embargo and five later score windows."""
    days = date_calendar(days)
    first_score = days.min() + pd.DateOffset(months=initial_months) + pd.Timedelta(days=gap_days)
    score_dates = days[days >= first_score]
    if len(score_dates) < n_folds:
        raise ValueError('Too few dates after the initial fitting window and embargo')
    result = []
    for positions in np.array_split(np.arange(len(score_dates)), n_folds):
        val = score_dates[positions]
        train = days[days < val.min() - pd.Timedelta(days=gap_days)]
        result.append((train, val))
    return result


def inner_stopping_dates(train_days, protocol, gap_days=8, fraction=0.15, block_days=7, seed=0):
    """Choose epochs inside outer fitting dates, then refit on all outer fitting rows before scoring."""
    dates = date_calendar(train_days)
    target = max(1, int(np.ceil(len(dates) * fraction)))
    if protocol == 'B':
        stopping = dates[-target:]
    else:
        blocks = calendar_blocks(dates, block_days)
        order = np.random.default_rng(seed).permutation(len(blocks))
        picked = []
        for i in order:
            picked.append(blocks[i].to_numpy())
            if sum(len(x) for x in picked) >= target:
                break
        stopping = date_calendar(np.concatenate(picked)) if picked else pd.DatetimeIndex([])
    fitting = dates.difference(stopping)
    fitting = fitting[far_from_dates(fitting, stopping, gap_days)]
    return fitting, stopping
