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


def test_quantile_mlp_outputs_do_not_cross_and_learn_the_spread():
    from dlnn.nets import QUANTILES, build_quantile_mlp, fit_early_stopping, predict_quantiles, set_seed
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 2)).astype('float32')
    y = (2 + X[:, 0] + rng.normal(size=3000) * (1 + (X[:, 1] > 0))).astype('float32')     # wider where x1 > 0
    set_seed(0)
    m = build_quantile_mlp(X[:2000], units=16, layers=1, dropout=0.0, learning_rate=1e-2)
    fit_early_stopping(m, X[:2000], y[:2000], X[2000:], y[2000:], max_epochs=150, patience=15)
    q = predict_quantiles(m, X[2000:])
    assert q.shape == (1000, len(QUANTILES)) and np.all(np.diff(q, axis=1) >= 0)
    cover = (y[2000:, None] <= q).mean(axis=0)
    assert abs(cover[9] - 0.5) < 0.06 and abs(cover[1] - 0.10) < 0.06 and abs(cover[17] - 0.90) < 0.06
    width = q[:, 17] - q[:, 1]
    assert width[X[2000:, 1] > 0].mean() > 1.5 * width[X[2000:, 1] <= 0].mean()


def test_multi_pinball_of_a_point_forecast_is_half_the_mae():
    from dlnn.nets import QUANTILES, multi_pinball
    y = np.array([0.0, 3.0, 10.0], 'float32')
    p = np.repeat(np.array([[1.0], [3.0], [4.0]], 'float32'), len(QUANTILES), axis=1)
    assert float(multi_pinball()(y, p)) == pytest.approx(0.5 * np.mean(np.abs(y - p[:, 0])), rel=1e-5)


def test_exceedance_probability_interpolates_and_has_a_tail():
    from dlnn.nets import exceedance_probability
    taus = np.array([0.25, 0.5, 0.75])
    q = np.array([[1.0, 2.0, 4.0]] * 6)
    p = np.array([exceedance_probability(q[:1], t, taus)[0] for t in (0.5, 1.0, 1.5, 2.0, 4.0, 6.0)])
    assert np.allclose(p[:5], [1 - 0.125, 0.75, 1 - 0.375, 0.5, 0.25])      # 0 mm .. q25 linear, then between knots
    assert np.isclose(p[5], 0.25 * 0.5)                                    # 2 mm past q75 = one tail scale: halves
    dry = exceedance_probability(np.zeros((1, 3)), 1.0, taus)[0]
    assert 0 <= dry < 1e-3                                                 # all quantiles 0: tiny, not exactly 0
    assert np.all(np.diff([exceedance_probability(q[:1], t, taus)[0] for t in np.linspace(0.1, 20, 50)]) <= 1e-12)
