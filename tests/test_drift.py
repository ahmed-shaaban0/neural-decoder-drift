import numpy as np
import pytest
from helpers import simulate

from bcidrift.drift import all_pairs, bootstrap_mean, trials_worth


def test_pairs_go_forward_in_time_and_show_drift():
    day_one = simulate(seed=0)[:2]
    day_two = simulate(seed=1, tuning_seed=7)[:2]  # the electrodes hear other neurons
    rows = all_pairs("ridge", [day_one, day_two])
    assert [(i, j) for i, j, _ in rows] == [(0, 0), (0, 1), (1, 1)]
    scores = {(i, j): result["r2"] for i, j, result in rows}
    assert scores[0, 0] > 0.7
    assert scores[0, 1] < 0.2


def test_days_must_share_their_electrodes():
    one, two = simulate()[:2], simulate()[:2]
    two[0].electrodes = two[0].electrodes[::-1]
    with pytest.raises(ValueError):
        all_pairs("ridge", [one, two])


def test_bootstrap_resamples_days():
    first, second = np.array([0, 0, 1]), np.array([1, 2, 2])
    mean, low, high = bootstrap_mean([1.0, 1.0, 1.0], first, second, 3)
    assert (mean, low, high) == (1, 1, 1)
    mean, low, high = bootstrap_mean([0.0, 0.0, 1.0], first, second, 3)
    assert mean == pytest.approx(1 / 3)
    assert low == 0 and high == 1


def test_worth_is_read_from_the_learning_curve():
    trials, curve = [5, 20, 80], [0.1, 0.5, 0.7]
    assert np.isclose(trials_worth(0.3, curve, trials), 10)
    assert trials_worth(0.0, curve, trials) == 0
    assert trials_worth(0.8, curve, trials) == np.inf
