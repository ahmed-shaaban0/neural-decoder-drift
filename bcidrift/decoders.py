"""Ridge regression and Kalman filter decoders.

Both take a recording and trials as bin ranges. `fit` reads spikes and velocity
of those trials only. `predict` reads spikes only and returns the velocity of
all bins of the trials, one trial after another.
"""

from dataclasses import dataclass

import numpy as np

from bcidrift.data import BIN_S


def trial_bins(trials):
    """Indices of all bins inside the trials."""
    return np.concatenate([np.arange(a, b) for a, b in trials])


@dataclass
class Scaler:
    """Standardise each electrode with the statistics of the fitting data.

    `floor` is the smallest spread that is divided by, so that a nearly silent
    electrode cannot blow up.
    """

    sqrt: bool
    floor: float

    def _transform(self, counts):
        counts = counts.astype(np.float64)
        return np.sqrt(counts) if self.sqrt else counts

    def fit(self, counts):
        values = self._transform(counts)
        self.mean = values.mean(axis=0)
        self.spread = np.maximum(values.std(axis=0), self.floor)
        return self

    def __call__(self, counts):
        return (self._transform(counts) - self.mean) / self.spread


@dataclass
class Ridge:
    """Linear map from the last `history` bins of all electrodes to velocity."""

    alpha: float = 1000.0
    history: int = 8  # 400 ms
    sqrt: bool = True
    floor: float = 0.1

    def _features(self, counts, trials):
        bins = trial_bins(trials)
        lagged = []
        for lag in range(self.history):
            past = bins - lag
            values = self.scaler(counts[np.maximum(past, 0)])
            values[past < 0] = 0  # before the recording started: the mean
            lagged.append(values)
        return np.concatenate(lagged, axis=1)

    def fit(self, recording, trials):
        bins = trial_bins(trials)
        self.scaler = Scaler(self.sqrt, self.floor).fit(recording.counts[bins])
        x = self._features(recording.counts, trials)
        y = recording.velocity[bins].astype(np.float64)
        self.x_mean, self.y_mean = x.mean(axis=0), y.mean(axis=0)
        x = x - self.x_mean
        gram = x.T @ x
        gram[np.diag_indices_from(gram)] += self.alpha
        self.weights = np.linalg.solve(gram, x.T @ (y - self.y_mean))
        return self

    def predict(self, recording, trials):
        x = self._features(recording.counts, trials)
        return (x - self.x_mean) @ self.weights + self.y_mean


@dataclass
class Kalman:
    """Kalman filter of Wu et al. (2006), restarted at every go cue.

    The state is the velocity, or position, velocity and acceleration with
    `kinematics`. Activity `lag` bins before the movement is observed. The noise
    covariance of the electrodes is shrunk towards its diagonal by `shrink`.
    """

    lag: int = 2
    kinematics: bool = True
    shrink: float = 0.5
    sqrt: bool = True
    floor: float = 0.1

    def _state(self, velocity, trial):
        v = velocity[trial[0] : trial[1]].astype(np.float64)
        if not self.kinematics:
            return v
        position = np.cumsum(v, axis=0) * BIN_S
        acceleration = np.diff(v, axis=0, prepend=v[:1]) / BIN_S
        return np.hstack([position, v, acceleration])

    def _observed(self, counts, trial):
        return self.scaler(counts[np.maximum(np.arange(*trial) - self.lag, 0)])

    def fit(self, recording, trials):
        self.scaler = Scaler(self.sqrt, self.floor).fit(recording.counts[trial_bins(trials)])
        states = [self._state(recording.velocity, t) for t in trials]
        observed = [self._observed(recording.counts, t) for t in trials]
        x, z = np.concatenate(states), np.concatenate(observed)
        self.x_mean, self.z_mean = x.mean(axis=0), z.mean(axis=0)
        x, z = x - self.x_mean, z - self.z_mean
        now = np.concatenate([s[1:] for s in states]) - self.x_mean
        before = np.concatenate([s[:-1] for s in states]) - self.x_mean
        small = 1e-6 * np.eye(x.shape[1])

        # State model x_t = A x_{t-1} + w and observation model z_t = H x_t + q.
        self.A = np.linalg.solve(before.T @ before + small, before.T @ now).T
        self.W = np.cov((now - before @ self.A.T).T) + small
        self.H = np.linalg.solve(x.T @ x + small, x.T @ z).T
        noise = z - x @ self.H.T
        q = noise.T @ noise / len(noise)
        self.Q = (1 - self.shrink) * q + self.shrink * np.diag(np.diag(q))
        self.Q[np.diag_indices_from(self.Q)] += 1e-6

        first = np.stack([s[0] for s in states])
        self.x_start = first.mean(axis=0) - self.x_mean
        self.P_start = np.cov(first.T) + small
        return self

    def _gains(self, steps):
        """The covariances do not depend on the data, so they are computed once."""
        weighted = np.linalg.solve(self.Q, self.H).T  # H' Q^-1
        information = weighted @ self.H
        covariances, p = [], self.P_start
        for step in range(steps):
            if step:
                p = self.A @ p @ self.A.T + self.W
            p = np.linalg.inv(np.linalg.inv(p) + information)
            covariances.append(p)
        return [p @ weighted for p in covariances]

    def predict(self, recording, trials):
        gains = self._gains(max(b - a for a, b in trials))
        velocity = slice(2, 4) if self.kinematics else slice(0, 2)
        decoded = []
        for trial in trials:
            z = self._observed(recording.counts, trial) - self.z_mean
            x = self.x_start
            for step, observation in enumerate(z):
                if step:
                    x = self.A @ x
                x = x + gains[step] @ (observation - self.H @ x)
                decoded.append(x[velocity] + self.x_mean[velocity])
        return np.array(decoded)
