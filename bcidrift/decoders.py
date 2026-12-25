"""Ridge regression and Kalman filter decoders.

Both take a recording and trials as bin ranges. `fit` reads spikes and velocity
of those trials only. `predict` reads spikes only and returns the velocity of
all bins of the trials, one trial after another.

`fit` can take a `prior`, a decoder fitted on another day, and a `strength`. The
new fit is then pulled towards the prior and keeps its scaling of the spikes.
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

    def fit(self, recording, trials, prior=None, strength=0.0):
        """`strength` is an extra penalty on the distance to the weights of `prior`."""
        bins = trial_bins(trials)
        if prior is None:
            self.scaler = Scaler(self.sqrt, self.floor).fit(recording.counts[bins])
        else:
            self.scaler = prior.scaler
        x = self._features(recording.counts, trials)
        y = recording.velocity[bins].astype(np.float64)
        self.x_mean, self.y_mean = x.mean(axis=0), y.mean(axis=0)
        x = x - self.x_mean
        gram = x.T @ x
        target = x.T @ (y - self.y_mean)
        gram[np.diag_indices_from(gram)] += self.alpha
        if prior is not None:
            gram[np.diag_indices_from(gram)] += strength
            target += strength * prior.weights
        self.weights = np.linalg.solve(gram, target)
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

    def fit(self, recording, trials, prior=None, strength=0.0):
        """`strength` is the number of bins that the data of `prior` count for."""
        if prior is None:
            counts = recording.counts[trial_bins(trials)]
            self.scaler = Scaler(self.sqrt, self.floor).fit(counts)
            strength = 0.0
        else:
            self.scaler = prior.scaler
        states = [self._state(recording.velocity, t) for t in trials]
        observed = [self._observed(recording.counts, t) for t in trials]
        x, z = np.concatenate(states), np.concatenate(observed)
        self.x_mean, self.z_mean = x.mean(axis=0), z.mean(axis=0)
        x, z = x - self.x_mean, z - self.z_mean
        now = np.concatenate([s[1:] for s in states]) - self.x_mean
        before = np.concatenate([s[:-1] for s in states]) - self.x_mean
        small = 1e-6 * np.eye(x.shape[1])

        # The prior adds `strength` bins with the moments of its own fit.
        xx, bb = x.T @ x + small, before.T @ before + small
        xz, bn = x.T @ z, before.T @ now
        if prior is not None:
            xx += strength * prior.state_moment
            xz += strength * prior.state_moment @ prior.H.T
            bb += strength * prior.before_moment
            bn += strength * prior.before_moment @ prior.A.T
        self.state_moment = x.T @ x / len(x)
        self.before_moment = before.T @ before / len(before)

        # State model x_t = A x_{t-1} + w and observation model z_t = H x_t + q.
        self.A = np.linalg.solve(bb, bn).T
        self.W = np.cov((now - before @ self.A.T).T) + small
        self.H = np.linalg.solve(xx, xz).T
        noise = z - x @ self.H.T
        q = noise.T @ noise / len(noise)

        first = np.stack([s[0] for s in states])
        self.x_start = first.mean(axis=0) - self.x_mean
        spread = np.cov(first.T) if len(first) > 1 else np.zeros_like(small)

        if prior is not None:
            share = strength / (strength + len(x))
            self.W = (1 - share) * self.W + share * prior.W
            q = (1 - share) * q + share * prior.noise_cov
            self.x_start = (1 - share) * self.x_start + share * prior.x_start
            spread = (1 - share) * spread + share * prior.P_start
        self.noise_cov = q
        self.P_start = spread + small
        self.Q = (1 - self.shrink) * q + self.shrink * np.diag(np.diag(q))
        self.Q[np.diag_indices_from(self.Q)] += 1e-6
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
