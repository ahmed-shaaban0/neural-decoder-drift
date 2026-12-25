"""Two simulated days of the same electrodes, with a change that is known.

Each electrode fires with a rate that depends on the coming cursor velocity and
on a few slow signals that all electrodes share. The shared signals give the
electrodes correlations that do not come from the movement, as in cortex.
"""

from dataclasses import dataclass, replace

import numpy as np

from bcidrift.data import BIN_S, Recording

DRIFTS = ("none", "gain", "lost", "turnover", "all")


@dataclass
class Population:
    baseline: np.ndarray  # (electrodes,) spikes per bin
    tuning: np.ndarray  # (electrodes, 2) spikes per bin per cm/s
    shared: np.ndarray  # (electrodes, signals) spikes per bin per unit of a shared signal
    gain: np.ndarray  # (electrodes,) factor on the rate
    extra: np.ndarray  # (electrodes,) spikes per bin added to the rate


def population(rng, n_electrodes=96, n_signals=6):
    preferred = rng.uniform(0, 2 * np.pi, n_electrodes)
    depth = rng.uniform(0, 0.016, n_electrodes)
    return Population(
        baseline=rng.uniform(0.2, 1.0, n_electrodes),
        tuning=depth[:, None] * np.stack([np.cos(preferred), np.sin(preferred)], axis=1),
        shared=rng.normal(0, 0.1, (n_electrodes, n_signals)),
        gain=np.ones(n_electrodes),
        extra=np.zeros(n_electrodes),
    )


def drift(old, kind, rng, fraction=0.25):
    """The population on a later day, and the electrodes that hear something else.

    gain: every electrode gets another gain and background rate. lost: a
    `fraction` of electrodes fall silent. turnover: a `fraction` pick up another
    neuron. all: the three together, with half the fraction for lost electrodes.
    """
    if kind not in DRIFTS:
        raise ValueError(f"unknown drift: {kind}")
    new = replace(old, **{key: value.copy() for key, value in vars(old).items()})
    n = len(old.baseline)
    order = rng.permutation(n)
    turned = order[: int(round(fraction * n))] if kind in ("turnover", "all") else order[:0]
    share = {"lost": fraction, "all": fraction / 2}.get(kind, 0)
    lost = order[len(turned) : len(turned) + int(round(share * n))]

    other = population(rng, n, old.shared.shape[1])
    for key in ("baseline", "tuning", "shared"):
        getattr(new, key)[turned] = getattr(other, key)[turned]
    if kind in ("gain", "all"):
        new.gain = rng.uniform(0.5, 1.5, n)
        new.extra = rng.uniform(0, 0.4, n)
    new.gain[lost] = new.extra[lost] = 0
    return new, np.sort(np.concatenate([turned, lost]))


def record(neurons, rng, n_trials=160, trial_bins=24):
    """Reaches in random directions. Spikes come two bins before the movement."""
    gap = 10
    n_bins = n_trials * (trial_bins + gap) + gap
    velocity = np.zeros((n_bins, 2), dtype=np.float32)
    trials = np.zeros((n_trials, 2), dtype=np.int64)
    profile = np.sin(np.linspace(0, np.pi, trial_bins))
    for i in range(n_trials):
        first = gap + i * (trial_bins + gap)
        angle = rng.uniform(0, 2 * np.pi)
        speed = rng.uniform(15, 35)
        direction = np.array([np.cos(angle), np.sin(angle)])
        velocity[first : first + trial_bins] = speed * profile[:, None] * direction
        trials[i] = first, first + trial_bins

    # Shared signals: unit variance, correlated over about half a second.
    keep = 0.9
    signals = rng.standard_normal((n_bins, neurons.shared.shape[1]))
    for t in range(1, n_bins):
        signals[t] = keep * signals[t - 1] + np.sqrt(1 - keep**2) * signals[t]

    future = np.roll(velocity, -2, axis=0)
    rate = neurons.baseline + future @ neurons.tuning.T + signals @ neurons.shared.T
    rate = neurons.gain * np.maximum(rate, 0.02) + neurons.extra
    recording = Recording(
        counts=rng.poisson(rate).astype(np.uint16),
        velocity=velocity,
        electrodes=np.array([f"e{i}" for i in range(len(neurons.baseline))]),
        go_cue=trials[:, 0] * BIN_S,
        stop=trials[:, 1] * BIN_S,
        result=np.array(["R"] * n_trials),
        flagged=np.array(False),
    )
    return recording, trials


def two_days(kind, seed):
    """(old recording, new recording, trials of both, changed electrodes)."""
    rng = np.random.default_rng(seed)
    neurons = population(rng)
    later, changed = drift(neurons, kind, rng)
    old, trials = record(neurons, rng)
    new, _ = record(later, rng)
    return old, new, trials, changed
