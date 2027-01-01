"""Self-recalibration on simulated days."""

import numpy as np
import pytest

from bcidrift.chain import Day, decode
from bcidrift.decoders import Ridge, trial_bins
from bcidrift.selfcal import Chain, pseudo_day, straighten
from bcidrift.simulate import two_days


def fit(recording, trials):
    return Ridge(alpha=300, sqrt=False, floor=0.1).fit(recording, trials)


def days(kind="gain"):
    old, new, trials, _ = two_days(kind, 0)
    return Day(old, trials), Day(new, trials)


def test_straighten_keeps_speed_and_gives_one_direction():
    velocity = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, -3.0]])
    out = straighten(velocity, np.array([[0, 2], [5, 7]]))
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), np.linalg.norm(velocity, axis=1))
    np.testing.assert_allclose(out[0] / 1, out[1])
    np.testing.assert_allclose(out[2] / 2, out[3] / 3)


def test_pseudo_labels_replace_all_velocity():
    _, new = days()
    bins = trial_bins(new.train)
    out = pseudo_day(new, np.ones((len(bins), 2))).recording.velocity
    assert np.all(out[bins] == 1)
    assert np.isnan(np.delete(out, bins, axis=0)).all()


@pytest.mark.parametrize("labels", ["output", "direction"])
def test_the_velocity_of_a_later_day_is_never_read(labels):
    home, new = days()
    out = []
    for spoil in (False, True):
        if spoil:
            new.recording.velocity[:] = np.nan
        chain = Chain(fit, home, floor=0.01, labels=labels)
        assert chain.update(new)
        out.append(decode("cue", chain.decoder, chain.view(new), new.test))
    np.testing.assert_array_equal(*out)


def test_a_day_the_decoders_disagree_on_is_rejected():
    home, new = days()
    chain = Chain(fit, home, floor=0.01, limit=1.01)
    assert not chain.update(new)
    assert chain.decoder is chain.first
