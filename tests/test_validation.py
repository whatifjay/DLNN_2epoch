import numpy as np
import pandas as pd

from dlnn.validation import month_folds


def test_folds_cover_each_day_once_and_keep_the_gap():
    days = pd.Series(pd.date_range('2024-02-01', '2025-09-30', freq='D'))
    folds = month_folds(days, n_folds=5, gap_days=8)
    val_count = np.sum([v for _, v in folds], axis=0)
    assert (val_count == 1).all()                                   # every day validates exactly once
    for train, val in folds:
        assert not (train & val).any()
        vd, td = days[val].to_numpy(), days[train].to_numpy()
        gap = np.abs(td[:, None] - vd[None, :]).min()
        assert gap > np.timedelta64(8, 'D')                          # no training day within 8 days of validation


def test_each_fold_mixes_seasons():
    days = pd.Series(pd.date_range('2024-02-01', '2025-09-30', freq='D'))
    for _, val in month_folds(days, n_folds=5):
        assert days[val].dt.month.nunique() == 4                     # 20 months / 5 folds, months 5 apart
