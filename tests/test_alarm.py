"""The alarm on simulated days and on a small table of scores."""

import numpy as np

from bcidrift.alarm import FEATURES, Home, fit_predictor, follow
from bcidrift.chain import Day
from bcidrift.decoders import Ridge
from bcidrift.simulate import two_days


def home_and(kind):
    old, new, trials, _ = two_days(kind, 0)
    day = Day(old, trials)
    decoders = [Ridge(alpha=a, sqrt=False, floor=0.1).fit(old, day.train) for a in (300, 30, 3000)]
    return Home(day, *decoders, floor=0.01), Day(new, trials)


def test_features_react_to_drift_and_ignore_velocity():
    home, same = home_and("none")
    _, changed = home_and("all")
    quiet, loud = home.features(same), home.features(changed)
    assert len(quiet) == len(FEATURES)
    assert np.all(loud[:4] > quiet[:4])  # the likelihood can move either way
    changed.recording.velocity[:] = np.nan
    np.testing.assert_array_equal(home.features(changed), loud)


def test_predictor_learns_a_linear_relation():
    x = np.random.default_rng(0).standard_normal((200, 3))
    y = 0.5 - 0.2 * x[:, 0]
    np.testing.assert_allclose(fit_predictor(x, y, penalty=1e-6)(x), y, atol=1e-6)


def test_follow_counts_sessions_and_loss():
    scores = np.array([[0.9, 0.8, 0.1, 0.0], [0, 0, 0, 0], [0, 0, 0.9, 0.7], [0, 0, 0, 0]])
    calibrated = np.full(4, 0.9)
    saved, lost = follow(0, 4, lambda h, d: scores[h, d] < 0.5, scores, calibrated)
    assert np.isclose(saved, 2 / 3)
    assert np.isclose(lost, (0.1 + 0.0 + 0.2) / 3)
