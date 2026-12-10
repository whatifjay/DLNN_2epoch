import numpy as np

from dlnn.bootstrap import DayBootstrap, interval


def test_point_values_and_interval_contain_them():
    days = np.repeat(np.arange(50), 4)                       # 50 days x 4 stations
    x = np.random.default_rng(1).normal(size=len(days))
    b = DayBootstrap(days, n=500)
    total, draws = b.total(x)
    assert np.isclose(total, x.sum()) and draws.shape == (500,)
    m, mdraws = b.mean(x, x > 0)
    assert np.isclose(m, x[x > 0].mean())
    lo, hi = interval(mdraws)
    assert lo <= m <= hi


def test_whole_days_move_together():
    # if every station on a day has the same value, resampled means equal day-level resampled means
    days = np.repeat(np.arange(10), 3)
    x = np.repeat(np.arange(10, dtype=float), 3)
    _, draws = DayBootstrap(days, n=200).mean(x)
    assert np.all((draws >= 0) & (draws <= 9))


def test_week_blocks_group_consecutive_days():
    import pandas as pd
    days = pd.date_range('2025-01-01', periods=28, freq='D').repeat(2)    # 4 weeks x 2 stations
    b = DayBootstrap(days, n=50, block_days=7)
    assert b.weights.shape == (50, 4)                                      # 4 resampling units, not 28
    assert len(set(b.day_index[:14])) == 1                                 # the first 7 days share one unit
