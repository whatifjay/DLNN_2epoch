import numpy as np

from dlnn.rain import category_scores, classes_from_exceedance, fit_logistic, matching_cutoff, predict_logistic


def test_perfect_and_always_dry_scores():
    obs = ['dry', 'light', 'heavy', 'very_heavy', 'dry']
    perfect = category_scores(obs, obs)
    assert perfect['accuracy'] == 1 and perfect['macro-F1'] == 1 and perfect['ETS >= heavy'] == 1
    dry = category_scores(obs, ['dry'] * 5)
    assert dry['POD >= light'] == 0 and dry['bias >= light'] == 0


def test_higher_class_needs_lower_ones():
    # second row passes the 'very_heavy' cut-off but not 'heavy', so it can only be 'light'
    s = [np.array([0.9, 0.9, 0.1]), np.array([0.9, 0.1, 0.1]), np.array([0.9, 0.9, 0.1])]
    assert list(classes_from_exceedance(s, [0.5, 0.5, 0.5])) == ['very_heavy', 'light', 'dry']


def test_matching_cutoff_reproduces_the_rate():
    x = np.arange(100.0)
    assert (x >= matching_cutoff(x, 0.2)).mean() == 0.2


def test_logistic_recovers_a_clear_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 1))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(0.5 + 2 * X[:, 0])))).astype(float)
    beta = fit_logistic(X, y, l2=0.0)
    assert abs(beta[0] - 0.5) < 0.2 and abs(beta[1] - 2) < 0.3
    assert predict_logistic(beta, np.array([[3.0]]))[0] > 0.95
