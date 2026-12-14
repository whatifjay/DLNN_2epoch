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
