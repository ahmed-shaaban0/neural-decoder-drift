"""Simulated recordings with known tuning."""

import numpy as np

from bcidrift.data import BIN_S, Recording


def simulate(n_trials=80, trial_bins=24, n_electrodes=40, gain=1.0, seed=0, tuning_seed=1):
    """Cosine tuned Poisson neurons during reaches in random directions.

    `tuning_seed` fixes the neurons, `seed` fixes the movements and the spikes.
    Spikes come one bin before the movement they encode.
    """
    rng = np.random.default_rng(seed)
    tuning_rng = np.random.default_rng(tuning_seed)
    preferred = tuning_rng.uniform(0, 2 * np.pi, n_electrodes)
    weights = gain * 0.04 * np.stack([np.cos(preferred), np.sin(preferred)], axis=1)
    baseline = tuning_rng.uniform(0.6, 1.5, n_electrodes)

    gap = 10
    n_bins = n_trials * (trial_bins + gap) + gap
    velocity = np.zeros((n_bins, 2), dtype=np.float32)
    trials = np.zeros((n_trials, 2), dtype=np.int64)
    profile = 25 * np.sin(np.linspace(0, np.pi, trial_bins))
    for i in range(n_trials):
        first = gap + i * (trial_bins + gap)
        angle = rng.uniform(0, 2 * np.pi)
        velocity[first : first + trial_bins] = profile[:, None] * [np.cos(angle), np.sin(angle)]
        trials[i] = first, first + trial_bins

    future = np.roll(velocity, -1, axis=0)
    rate = np.maximum(baseline + future @ weights.T, 0.05)
    recording = Recording(
        counts=rng.poisson(rate).astype(np.uint16),
        velocity=velocity,
        electrodes=np.array([f"e{i}" for i in range(n_electrodes)]),
        go_cue=trials[:, 0] * BIN_S,
        stop=trials[:, 1] * BIN_S,
        result=np.array(["R"] * n_trials),
        flagged=np.array(False),
    )
    return recording, trials, preferred
