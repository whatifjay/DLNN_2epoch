"""Intervals for station-day statistics by resampling whole days.

Stations on the same day share the weather, so station-days are not independent: resampling rows would give
intervals that are far too narrow. Weather also persists for several days (a storm spans 3-5), so resampling
single days can still be too optimistic: `block_days=7` resamples whole calendar weeks instead. Build one
DayBootstrap per set of rows; every statistic computed from it then uses the same resamples, so differences
between methods are compared on the same draws.
"""
import numpy as np


class DayBootstrap:
    def __init__(self, days, n=1000, seed=0, block_days=1):
        d = np.asarray(days, dtype='datetime64[D]').astype('int64')
        units = (d - d.min()) // block_days               # consecutive days in fixed blocks of `block_days`
        codes, self.day_index = np.unique(units, return_inverse=True)
        n_days = len(codes)
        rng = np.random.default_rng(seed)
        # times each day is drawn, per resample
        self.weights = np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days) for _ in range(n)])

    def _draws(self, values):
        return self.weights @ np.bincount(self.day_index, np.asarray(values, float), self.weights.shape[1])

    def total(self, values):
        """Sum of a per-row quantity: (value, resampled values)."""
        return float(np.sum(values)), self._draws(values)

    def mean(self, values, rows=None):
        """Mean of `values` over the boolean mask `rows` (default: all rows): (value, resampled values)."""
        rows = np.ones(len(self.day_index), bool) if rows is None else np.asarray(rows, bool)
        v = np.where(rows, np.asarray(values, float), 0.0)
        return v.sum() / rows.sum(), self._draws(v) / self._draws(rows)


def interval(draws, level=95):
    """Percentile interval of resampled values."""
    tail = (100 - level) / 2
    return tuple(np.percentile(draws, [tail, 100 - tail]))
