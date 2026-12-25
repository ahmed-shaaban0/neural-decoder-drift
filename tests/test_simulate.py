"""The repairs on simulated drift, where the true change is known."""

import numpy as np
import pytest

from bcidrift.decoders import Ridge, trial_bins
from bcidrift.evaluate import score
from bcidrift.methods import new_decoder, with_prior, without_labels
from bcidrift.repairs import changed_electrodes
from bcidrift.simulate import drift, population, two_days
from bcidrift.trials import split

SETTINGS = {
    "nothing": {},
    "rescale": {"floor": 0.01},
    "coral": {"ridge": 0.1},
    "factors": {"n_factors": 8, "stable": 0.6, "floor": 0.01},
    "self_training": {"rounds": 2, "strength": 1000, "align": True, "floor": 0.01},
    "drop": {"fraction": 0.25, "score": "profile", "floor": 0.01},
}


def make():
    return Ridge(alpha=300, sqrt=False, floor=0.1)


def repaired(kind, method, seed=0):
    old, new, trials, _ = two_days(kind, seed)
    train, test = split(trials)
    decoder, view = without_labels(method, make, old, train, new, train, **SETTINGS[method])
    return score(decoder, view, test)["r2"]


def test_the_change_is_the_one_asked_for():
    rng = np.random.default_rng(0)
    old = population(rng)
    for kind, n_changed in (("none", 0), ("gain", 0), ("lost", 24), ("turnover", 24), ("all", 36)):
        new, changed = drift(old, kind, rng)
        assert len(changed) == n_changed
        same = np.setdiff1d(np.arange(96), changed)
        assert np.array_equal(new.tuning[same], old.tuning[same])
        silent = np.flatnonzero((new.gain == 0) & (new.extra == 0))
        assert len(silent) == {"lost": 24, "all": 12}.get(kind, 0)


@pytest.mark.parametrize("method", SETTINGS)
def test_repairs_do_no_harm_without_drift(method):
    assert repaired("none", method) > repaired("none", "nothing") - 0.08


@pytest.mark.parametrize("method", ["rescale", "coral", "factors"])
def test_alignment_helps_after_new_gains(method):
    assert repaired("gain", method) > repaired("gain", "nothing") + 0.03


def test_lost_and_replaced_electrodes_are_found():
    old, new, trials, changed = two_days("all", 0)
    bins = trial_bins(split(trials)[0])
    found = changed_electrodes(
        old.counts[bins].astype(float), new.counts[bins].astype(float), len(changed) / 96, "profile"
    )
    assert len(np.intersect1d(found, changed)) >= 0.75 * len(changed)


def test_dropping_changed_electrodes_helps():
    assert repaired("turnover", "drop") > repaired("turnover", "rescale") + 0.03


def test_labelled_trials_recalibrate():
    old, new, trials, _ = two_days("all", 0)
    train, test = split(trials)
    few, many = (score(*new_decoder(make, new, train[:n]), test)["r2"] for n in (5, 80))
    assert many > few + 0.1
    fitted = with_prior(make, old, train, new, train, train[:10], 1000, True, 0.01)
    assert score(*fitted, test)["r2"] > score(*new_decoder(make, new, train[:10]), test)["r2"]


def test_only_the_labelled_trials_of_the_new_day_are_read():
    old, new, trials, _ = two_days("all", 0)
    train, test = split(trials)
    prior = {"strength": 1000, "align": True, "floor": 0.01}

    def outputs():
        fits = [without_labels(m, make, old, train, new, train, **s) for m, s in SETTINGS.items()]
        fits.append(with_prior(make, old, train, new, train, train[:10], **prior))
        fits.append(new_decoder(make, new, train[:10]))
        return [decoder.predict(view, test) for decoder, view in fits]

    expected = outputs()
    # Spoil the velocity of the new day everywhere except the ten labelled trials.
    keep = new.velocity[trial_bins(train[:10])]
    new.velocity[:] = np.nan
    new.velocity[trial_bins(train[:10])] = keep
    for before, after in zip(expected, outputs(), strict=True):
        assert np.allclose(before, after)
