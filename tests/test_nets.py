import numpy as np
import pytest

keras = pytest.importorskip('keras')        # the dl extra is optional


def test_pinball_at_the_median_is_half_the_mae():
    from dlnn.nets import make_loss
    y, p = np.array([0.0, 2.0, 10.0], 'float32'), np.array([[1.0], [2.0], [4.0]], 'float32')
    got = float(make_loss('quantile', quantile=0.5)(y, p))
    assert got == pytest.approx(0.5 * np.mean(np.abs(y - p.ravel())))


def test_pinball_penalises_under_forecasts_more_at_high_quantiles():
    from dlnn.nets import make_loss
    y = np.array([10.0], 'float32')
    under, over = np.array([[8.0]], 'float32'), np.array([[12.0]], 'float32')
    loss = make_loss('quantile', quantile=0.9)
    assert float(loss(y, under)) == pytest.approx(0.9 * 2) and float(loss(y, over)) == pytest.approx(0.1 * 2)


def test_huber_delta_is_passed_through():
    from dlnn.nets import make_loss
    assert make_loss('huber', huber_delta=2.0).get_config()['delta'] == 2.0
    assert make_loss('huber').get_config()['delta'] == 5.0          # the project's fixed default
