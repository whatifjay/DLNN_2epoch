import numpy as np

from dlnn.temperature import grid_cell, scores


def test_grid_cell_snaps_to_quarter_degree():
    assert grid_cell([38.61, 38.49, 38.49], [-7.80, -7.63, -7.88]) == ['38.50_-7.75', '38.50_-7.75', '38.50_-8.00']
    assert grid_cell([38.13], [-7.87]) == ['38.25_-7.75']


def test_scores_ignore_missing_pairs():
    s = scores([10, 12, np.nan, 14], [11, 11, 5, np.nan])
    assert s == {'MAE': 1.0, 'RMSE': 1.0, 'bias': 0.0, 'hours': 2}
