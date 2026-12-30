"""Decoding without the start of a trial.

The decoders run through a whole session, breaks and failed trials included,
and are never reset or told that a trial begins. `stream(recording, first, end)`
reads the spikes of the bins [first, end) and gives the velocity of each of them.
"""

from dataclasses import dataclass

import numpy as np

from bcidrift.decoders import Kalman, Ridge, Scaler, trial_bins
from bcidrift.recurrent import Recurrent, _sigmoid
from bcidrift.trials import MAX_SPEED


def valid_segments(recording, first, end, max_speed=MAX_SPEED, shortest=16):
    """Bin ranges inside [first, end) without gaps or jumps of the cursor."""
    speed = np.linalg.norm(recording.velocity[first:end], axis=1)
    valid = np.concatenate([[False], np.isfinite(speed) & (speed <= max_speed), [False]])
    edges = np.flatnonzero(np.diff(valid.astype(int))).reshape(-1, 2) + first
    return edges[edges[:, 1] - edges[:, 0] >= shortest]


def training_ranges(recording, train, bins):
    """What a decoder is fitted on: the training trials (`bins` = "trials") or
    everything between the first and the last of them ("all")."""
    if bins == "trials":
        return train
    if bins != "all":
        raise ValueError(f"unknown bins: {bins}")
    return valid_segments(recording, train[0, 0], train[-1, 1])


@dataclass
class StreamRidge(Ridge):
    """Ridge regression that may also be fitted between the trials."""

    bins: str = "trials"

    def fit(self, recording, train):
        return super().fit(recording, training_ranges(recording, train, self.bins))

    def stream(self, recording, first, end):
        start = max(first - self.history + 1, 0)
        z = self.scaler(recording.counts[start:end])
        # Bins before the recording started count as the mean, as in Ridge.
        z = np.concatenate([np.zeros((start - first + self.history - 1, z.shape[1])), z])
        weights = self.weights.reshape(self.history, z.shape[1], 2)
        out = self.y_mean - self.x_mean @ self.weights
        for lag in range(self.history):
            out = out + z[self.history - 1 - lag : len(z) - lag] @ weights[lag]
        return out


@dataclass
class StreamKalman(Kalman):
    """Kalman filter with its steady gain and no restarts.

    With `kinematics` the position is measured from the start of the stream.
    """

    bins: str = "trials"
    settle: int = 200  # steps after which the gain no longer changes

    def fit(self, recording, train):
        return super().fit(recording, training_ranges(recording, train, self.bins))

    def stream(self, recording, first, end):
        gain = self._gains(self.settle)[-1]
        z = self._observed(recording.counts, (first, end)) - self.z_mean
        push = z @ gain.T
        carry = self.A - gain @ self.H @ self.A
        x = np.zeros(len(carry))
        states = np.zeros((len(z), len(carry)))
        for t, step in enumerate(push):
            x = carry @ x + step
            states[t] = x
        velocity = slice(2, 4) if self.kinematics else slice(0, 2)
        return states[:, velocity] + self.x_mean[velocity]


@dataclass
class StreamRecurrent(Recurrent):
    """The recurrent network trained on windows that start at random moments.

    Every epoch draws one window of `length` bins per training trial. With
    `near` it holds bins of that trial, at a random place in the window.
    Otherwise it may lie anywhere between the first and the last training trial.
    The first `warmup` bins of a window are not scored. `bins` says whether the
    velocity between the trials is learned too.
    """

    length: int = 48
    near: bool = True
    bins: str = "trials"

    def _window_starts(self, train, rng):
        low, high = train[0, 0], train[-1, 1] - self.length
        if not self.near:
            return rng.integers(low, high + 1, len(train))
        # At least one scored bin of the trial, from its first to its last.
        return np.clip(
            rng.integers(train[:, 0] - self.length + 1, train[:, 1] - self.warmup), low, high
        )

    def fit(self, recording, train):
        rng = np.random.default_rng(self.seed)
        ranges = training_ranges(recording, train, self.bins)
        bins = trial_bins(ranges)
        self.scaler = Scaler(False, self.floor).fit(recording.counts[bins])
        velocity = recording.velocity[bins].astype(np.float64)
        self.y_mean, self.y_spread = velocity.mean(axis=0), velocity.std()

        first, end = train[0, 0], train[-1, 1]
        x = self.scaler(recording.counts[first:end]).astype(np.float32)
        scored = np.zeros((end - first, 1), dtype=np.float32)
        scored[bins - first] = 1
        target = np.nan_to_num((recording.velocity[first:end] - self.y_mean) / self.y_spread)
        target = target.astype(np.float32)

        self._start(x.shape[1], rng)
        steps = np.arange(self.length)[:, None]
        for epoch in range(self.epochs):
            starts = rng.permutation(self._window_starts(train, rng)) - first
            for i in range(0, len(starts), self.batch):
                window = steps + starts[i : i + self.batch]
                mask = scored[window]
                mask[: self.warmup] = 0
                self._step(x[window], target[window], mask, epoch, rng)
        return self


def run_network(network, recording, first, end):
    """Run a recurrent network, however it was trained, through [first, end)."""
    weights, units = network.weights, network.units
    z = network.scaler(recording.counts[first:end]).astype(np.float32)
    drive = z @ weights["input"] + weights["bias"]
    gates, recurrent = weights["gates"], weights["recurrent"]
    states = np.zeros((len(z) + 1, units), dtype=np.float32)
    for t in range(len(z)):
        h = states[t]
        both = _sigmoid(drive[t, : 2 * units] + h @ gates)
        update, reset = both[:units], both[units:]
        candidate = np.tanh(drive[t, 2 * units :] + (reset * h) @ recurrent)
        states[t + 1] = h + update * (candidate - h)
    out = states[1:] @ weights["output"] + weights["offset"]
    return out * network.y_spread + network.y_mean
