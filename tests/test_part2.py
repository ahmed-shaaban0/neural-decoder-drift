from dataclasses import replace

import numpy as np
import pytest
from helpers import simulate

from bcidrift import repairs
from bcidrift.causal import Reference, RunningSums, rescale_from, rescale_running
from bcidrift.chain import Day, decode, reference, rescaled, running_sums, scores, seen_bins
from bcidrift.decoders import Ridge, trial_bins
from bcidrift.recurrent import Recurrent
from bcidrift.stream import (
    StreamKalman,
    StreamRecurrent,
    StreamRidge,
    run_network,
    training_ranges,
    valid_segments,
)

SETTINGS = {"floor": 0.3, "prior": 30, "running_prior": 30, "half_life": 500}


def days():
    old, trials, _ = simulate()
    new, _, _ = simulate(seed=2, gain=0.6)
    return Day(old, trials), Day(new, trials)


def changed_future(recording, now):
    """The same recording with other spikes after bin `now`."""
    counts = recording.counts.copy()
    counts[now + 1 :] = 7
    return replace(recording, counts=counts)


@pytest.mark.parametrize("timing", ["cue", "stream"])
@pytest.mark.parametrize("half_life", [None, 100])
def test_running_rescaling_reads_no_future_bin(timing, half_life):
    old, new = days()
    now = new.trials[30, 0] + 5
    views = []
    for recording in (new.recording, changed_future(new.recording, now)):
        day = Day(recording, new.trials)
        sums = running_sums(timing, day, half_life)
        view = rescaled(timing, day, reference(timing, old), "running", SETTINGS, sums)
        views.append(view.counts)
    assert np.array_equal(views[0][: now + 1], views[1][: now + 1])
    assert not np.allclose(views[0][now + 1 :], views[1][now + 1 :])


@pytest.mark.parametrize("half_life", [None, 50])
def test_running_sums_match_a_direct_computation(half_life):
    old, new = days()
    bins = seen_bins("cue", new.trials)
    ref = reference("cue", old)
    sums = RunningSums.of(new.recording, bins, half_life)
    view = rescale_running(new.recording, sums, ref, 20, 0.3).counts
    for now in (bins[0], bins[40], bins[41] + 3, bins[-1]):
        past = bins[bins <= now]
        age = np.arange(len(past))[::-1]
        weight = np.ones(len(past)) if half_life is None else 0.5 ** (age / half_life)
        fade = 1 if half_life is None else 0.5 ** (len(past) / half_life)
        x = new.recording.counts[past].astype(float)
        total = weight.sum() + 20 * fade
        mean = (weight @ x + 20 * fade * ref.mean) / total
        square = (weight @ x**2 + 20 * fade * (ref.mean**2 + ref.spread**2)) / total
        gain = np.maximum(ref.spread, 0.3) / np.maximum(np.sqrt(square - mean**2), 0.3)
        assert np.allclose(view[now], (new.recording.counts[now] - mean) * gain + ref.mean)


def test_rescaling_with_all_trials_is_the_method_of_part_one():
    old, new = days()
    view = rescaled("cue", new, reference("cue", old), "all", SETTINGS)
    expected = repairs.rescale(old.recording, old.train, new.recording, new.train, 0.3)[1]
    assert np.allclose(view.counts, expected.counts)


@pytest.mark.parametrize("timing", ["cue", "stream"])
def test_first_trials_are_the_only_ones_read(timing):
    old, new = days()
    ref = reference(timing, old)
    end = new.trials[4, 1]
    other = Day(changed_future(new.recording, end - 1), new.trials)
    views = [rescaled(timing, d, ref, 5, SETTINGS).counts for d in (new, other)]
    assert np.array_equal(views[0][:end], views[1][:end])


def test_a_huge_prior_changes_nothing():
    old, new = days()
    ref = Reference.of(old.recording.counts)
    view = rescale_from(new.recording, trial_bins(new.trials[:2]), ref, 1e12, 0.01)
    assert np.allclose(view.counts, new.recording.counts, atol=1e-4)


def stream_decoders():
    return [
        StreamRidge(alpha=300, sqrt=False, floor=1.0),
        StreamKalman(kinematics=False, sqrt=False, floor=1.0),
        StreamRecurrent(units=16, epochs=20, length=32),
    ]


@pytest.mark.parametrize("decoder", stream_decoders(), ids=["ridge", "kalman", "recurrent"])
def test_decoding_the_stream_reads_no_future_spikes_and_no_velocity(decoder):
    old, new = days()
    decoder.fit(old.recording, old.train)
    decoded = decode("stream", decoder, new.recording, new.trials)
    now = new.trials[30, 0] + 5
    other = changed_future(new.recording, now)
    other.velocity = np.full_like(other.velocity, np.nan)
    again = decode("stream", decoder, other, new.trials)
    before = trial_bins(new.trials) <= now
    assert np.allclose(decoded[before], again[before])
    assert not np.allclose(decoded[~before], again[~before])


@pytest.mark.parametrize("decoder", stream_decoders(), ids=["ridge", "kalman", "recurrent"])
@pytest.mark.parametrize("bins", ["trials", "all"])
def test_test_trials_do_not_enter_the_fit(decoder, bins):
    old, _ = days()
    decoder = replace(decoder, bins=bins)
    first = decoder.fit(old.recording, old.train).weights if hasattr(decoder, "alpha") else None
    out = decode("stream", decoder.fit(old.recording, old.train), old.recording, old.trials)
    spoiled = changed_future(old.recording, old.train[-1, 1] - 1)
    spoiled.velocity = old.recording.velocity.copy()
    spoiled.velocity[old.train[-1, 1] :] = 1000
    again = decoder.fit(spoiled, old.train)
    assert np.array_equal(out, decode("stream", again, old.recording, old.trials))
    if first is not None:
        assert np.array_equal(first, again.weights)


def test_ridge_on_the_stream_is_ridge_on_the_trials():
    old, _ = days()
    kwargs = {"alpha": 300, "sqrt": False, "floor": 1.0}
    stream = StreamRidge(**kwargs).fit(old.recording, old.train)
    plain = Ridge(**kwargs).fit(old.recording, old.train)
    expected = plain.predict(old.recording, old.trials)
    for timing in ("cue", "stream"):
        assert np.allclose(decode(timing, stream, old.recording, old.trials), expected)
    # Also from the very first bin of a recording.
    assert np.allclose(stream.stream(old.recording, 0, 40), plain.predict(old.recording, [(0, 40)]))


def test_the_network_gives_the_same_bin_by_bin_and_in_batches():
    old, _ = days()
    network = Recurrent(units=8, epochs=2).fit(old.recording, old.train)
    a, b = old.test[0]
    decoded = run_network(network, old.recording, a - network.warmup, b)[network.warmup :]
    assert np.allclose(decoded, network.predict(old.recording, old.test[:1]), atol=1e-4)


def test_the_steady_gain_agrees_with_the_filter_after_a_while():
    old, _ = days()
    decoder = StreamKalman(kinematics=False, sqrt=False, floor=1.0).fit(old.recording, old.train)
    whole = [(old.trials[0, 0], old.trials[9, 1])]
    filtered = decoder.predict(old.recording, whole)
    assert np.allclose(decoder.stream(old.recording, *whole[0])[100:], filtered[100:], atol=1e-3)


def test_windows_start_anywhere_but_hold_a_scored_bin_of_their_trial():
    old, _ = days()
    train = old.train
    decoder = StreamRecurrent(length=32)
    rng = np.random.default_rng(0)
    offsets = []
    for _ in range(50):
        starts = decoder._window_starts(train, rng)
        offsets.append(starts - train[:, 0])
        assert starts.min() >= train[0, 0] and starts.max() + 32 <= train[-1, 1]
        inner = slice(2, -2)
        assert np.all(starts[inner] + decoder.warmup < train[inner, 1])
        assert np.all(starts[inner] + 32 > train[inner, 0])
    assert np.std(offsets) > 8


def test_jumps_split_the_stream():
    old, _ = days()
    recording = replace(old.recording, velocity=old.recording.velocity.copy())
    recording.velocity[300] = np.nan
    recording.velocity[600] = 500
    assert valid_segments(recording, 100, 1000).tolist() == [[100, 300], [301, 600], [601, 1000]]
    with pytest.raises(ValueError):
        training_ranges(recording, old.train, "some")


def test_scores_use_the_test_trials_and_the_late_trials():
    old, _ = days()
    decoder = StreamRidge(alpha=300, sqrt=False, floor=1.0).fit(old.recording, old.train)
    good = scores("cue", decoder, old.recording, old)
    noisy = replace(old.recording, counts=old.recording.counts.copy())
    noisy.counts[: old.trials[19, 1]] = 0
    assert scores("cue", decoder, noisy, old) == good
    noisy.counts[: old.train[-1, 1]] = 0
    worse = scores("cue", decoder, noisy, old)
    assert worse["r2"] == good["r2"] and worse["r2_late"] < good["r2_late"]
