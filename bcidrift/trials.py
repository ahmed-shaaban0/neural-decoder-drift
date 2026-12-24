"""Choose trials, split them in time and correct the cursor scale.

A trial is a range of bins [first, end) from the go cue to the end of the trial.
"""

from dataclasses import replace

import numpy as np

from bcidrift.data import BIN_S, load

MAX_SPEED = 60.0  # cm/s. Faster samples are jumps of the cursor, not reaches.
TRAIN_FRACTION = 0.7

# Median distance the cursor travels on a rewarded reach in the unflagged
# sessions of the main set. Used to rescale the flagged sessions.
REACH_CM = 7.6


def select_trials(recording, max_speed=MAX_SPEED):
    """Rewarded trials with a complete and plausible velocity trace, in time order."""
    chosen = []
    for go, stop, result in zip(recording.go_cue, recording.stop, recording.result, strict=True):
        if result != "R" or not np.isfinite(go) or not np.isfinite(stop):
            continue
        first = int(np.ceil(go / BIN_S - 1e-6))
        end = int(np.floor(stop / BIN_S + 1e-6))
        if first < 0 or end > len(recording.velocity) or end - first < 2:
            continue
        speed = np.linalg.norm(recording.velocity[first:end], axis=1)
        if np.all(np.isfinite(speed)) and speed.max() <= max_speed:
            chosen.append((first, end))
    return np.array(chosen, dtype=np.int64).reshape(-1, 2)


def split(trials, fraction=TRAIN_FRACTION):
    """The first part of a day for fitting, the rest for testing."""
    n_train = int(round(fraction * len(trials)))
    return trials[:n_train], trials[n_train:]


def reach_distance(recording, trials):
    """Median distance between the start and the end of the cursor path."""
    paths = [recording.velocity[a:b].sum(axis=0) * BIN_S for a, b in trials]
    return float(np.median(np.linalg.norm(paths, axis=1)))


def correct_scale(recording, trials):
    """Rescale the velocity of a flagged session to the usual reach distance.

    The factor is one number per session, taken from the training trials only.
    """
    if not recording.flagged:
        return recording
    train, _ = split(trials)
    factor = REACH_CM / reach_distance(recording, train)
    return replace(recording, velocity=recording.velocity * np.float32(factor))


def load_day(session, rescale=True):
    """A cached session and its trials, ready for the decoders."""
    recording = load(session)
    trials = select_trials(recording)
    if rescale:
        recording = correct_scale(recording, trials)
    return recording, trials
