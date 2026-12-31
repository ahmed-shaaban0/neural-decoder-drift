from dataclasses import replace

import numpy as np
from helpers import simulate

from bcidrift.chain import Day
from bcidrift.decoders import trial_bins
from bcidrift.manydays import join
from bcidrift.recurrent import Recurrent


def day(seed, gain=1.0):
    recording, trials, _ = simulate(seed=seed, gain=gain)
    return Day(recording, trials)


def test_join_keeps_the_home_day_and_the_bins_of_each_trial():
    old, home = day(1, 0.6), day(2)
    recording, trials = join("cue", [old, home], home, floor=0.3)
    assert len(trials) == len(old.train) + len(home.train)
    later = trials[len(old.train) :]
    assert np.array_equal(
        recording.counts[trial_bins(later)], home.recording.counts[trial_bins(home.train)]
    )
    assert np.array_equal(
        recording.velocity[trial_bins(trials)],
        np.concatenate([d.recording.velocity[trial_bins(d.train)] for d in (old, home)]),
    )
    earlier = recording.counts[trial_bins(trials[: len(old.train)])]
    wanted = home.recording.counts[trial_bins(home.train)]
    np.testing.assert_allclose(earlier.mean(axis=0), wanted.mean(axis=0), atol=1e-9)


def test_join_reads_nothing_of_the_test_trials():
    old, home = day(1), day(2)
    changed = []
    for d in (old, home):
        counts = d.recording.counts.copy()
        velocity = d.recording.velocity.copy()
        counts[d.train[-1, 1] :] = 9
        velocity[d.train[-1, 1] :] = 9
        changed.append(Day(replace(d.recording, counts=counts, velocity=velocity), d.trials))
    first, _ = join("cue", [old, home], home, floor=0.3)
    second, _ = join("cue", changed, changed[1], floor=0.3)
    assert np.array_equal(first.counts, second.counts)
    assert np.array_equal(first.velocity, second.velocity)


def test_one_day_joined_with_itself_trains_the_same_network():
    home = day(2)
    recording, trials = join("cue", [home], home, floor=0.3)
    settings = {"units": 8, "epochs": 2}
    a = Recurrent(**settings).fit(recording, trials)
    b = Recurrent(**settings).fit(home.recording, home.train)
    assert all(np.array_equal(a.weights[k], b.weights[k]) for k in a.weights)


def test_dropping_electrodes_changes_training_only_when_asked():
    home = day(2)

    def fit(**more):
        network = Recurrent(units=8, epochs=2, **more)
        return network.fit(home.recording, home.train).weights["input"]

    assert np.array_equal(fit(), fit(drop_electrodes=0.0))
    assert not np.allclose(fit(), fit(drop_electrodes=0.3))
