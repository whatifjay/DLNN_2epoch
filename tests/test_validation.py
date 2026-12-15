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


def test_fixed_holdout_and_stratified_blocks_are_deterministic_and_purged():
    from dlnn.validation import calendar_blocks, fixed_block_holdout, stratified_block_folds
    days = pd.date_range('2024-02-03', '2026-09-29')
    availability = pd.DataFrame({'A': 1, 'B': (days.day % 11 != 0).astype(int)}, index=days)
    heldout = fixed_block_holdout(days, availability, seed=0)
    assert heldout.equals(fixed_block_holdout(days, availability, seed=0)) and len(heldout) == 146
    for block, gap in [(3, 0), (7, 3), (14, 5), (28, 8)]:
        dev, folds = stratified_block_folds(days, heldout, block, gap, availability=availability, seed=0)
        again, repeated = stratified_block_folds(days, heldout, block, gap, availability=availability, seed=0)
        assert dev.equals(again) and set(dev).isdisjoint(heldout)
        assert sum(len(v) for _, v in folds) == len(dev)
        assert set().union(*(set(v) for _, v in folds)) == set(dev)
        for (train, val), (train2, val2) in zip(folds, repeated):
            assert train.equals(train2) and val.equals(val2)
            assert set(train).isdisjoint(val) and set(val).isdisjoint(heldout)
            if len(train):
                t = train.to_numpy(dtype='datetime64[D]')
                v = val.to_numpy(dtype='datetime64[D]')
                h = heldout.to_numpy(dtype='datetime64[D]')
                assert np.abs(t[:, None] - v).min() > np.timedelta64(gap, 'D')
                assert np.abs(t[:, None] - h).min() > np.timedelta64(gap, 'D')
            for b in calendar_blocks(dev, block):
                assert b.isin(val).all() or not b.isin(val).any()


def test_expanding_initial_window_precedes_gap_and_has_no_future_training():
    from dlnn.validation import expanding_folds
    dates = pd.date_range('2024-02-03', '2025-09-22')
    folds = expanding_folds(dates)
    assert len(folds) == 5
    assert folds[0][0].min() == dates.min() and folds[0][0].max() == pd.Timestamp('2025-02-02')
    assert folds[0][1].min() == pd.Timestamp('2025-02-11')
    seen = set()
    for i, (train, val) in enumerate(folds):
        assert train.max() < val.min() - pd.Timedelta(days=8)
        assert train.max() < val.min() - pd.Timedelta(days=7)  # earliest lead7 issue day
        assert seen.isdisjoint(val)
        seen.update(val)
        if i:
            assert set(folds[i - 1][0]).issubset(train)
    assert seen == set(pd.date_range('2025-02-11', '2025-09-22'))
    assert set(dates[:366]).isdisjoint(seen)  # warmup never gets fabricated OOF predictions


def test_inner_stopping_is_isolated_and_calendar_blocks_never_bridge_gaps():
    from dlnn.validation import calendar_blocks, inner_stopping_dates
    dates = pd.date_range('2024-01-01', '2025-06-30').difference(pd.date_range('2024-06-01', '2024-06-20'))
    for protocol in ('A', 'B', 'C'):
        fit, stop = inner_stopping_dates(dates, protocol, gap_days=8)
        assert set(fit).issubset(dates) and set(stop).issubset(dates) and set(fit).isdisjoint(stop)
        delta = np.abs(fit.to_numpy(dtype='datetime64[D]')[:, None] - stop.to_numpy(dtype='datetime64[D]')).min()
        assert delta > np.timedelta64(8, 'D')
        if protocol == 'B':
            assert fit.max() < stop.min() - pd.Timedelta(days=8)
    for block in calendar_blocks(dates, 28):
        assert (np.diff(block.to_numpy(dtype='datetime64[D]')) == np.timedelta64(1, 'D')).all()
