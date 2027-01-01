"""Predict the score of a day without its labels, and ask for calibration.

The features compare the training spikes of a new day with the day the decoder
was fitted on. No velocity of the new day is read.
"""

import numpy as np

from bcidrift.chain import decode, reference, rescaled, seen_bins
from bcidrift.factors import fit_factors
from bcidrift.metrics import r2

FEATURES = ("rate_shift", "correlation_change", "decoder_disagreement",
            "seed_disagreement", "likelihood_drop")  # fmt: skip
N_FACTORS = 10
FLOOR = 0.3  # smallest spread in spikes per bin when electrodes are compared


def correlations(counts):
    z = counts - counts.mean(axis=0)
    z = z / np.maximum(z.std(axis=0), FLOOR)
    return z.T @ z / len(z)


def log_likelihood(model, activity):
    """Mean log likelihood of a bin under a factor analysis model."""
    cov = model.loadings @ model.loadings.T + np.diag(model.noise)
    centred = activity - model.mean
    distance = np.einsum("ti,ti->t", centred, np.linalg.solve(cov, centred.T).T)
    constant = len(cov) * np.log(2 * np.pi)
    return float(-0.5 * (constant + np.linalg.slogdet(cov)[1] + distance.mean()))


class Home:
    """The day of the last calibration with its decoders.

    `network` is the decoder whose score is predicted. `ridge` and `other` (a
    network of another seed) are only there to disagree with it.
    """

    def __init__(self, day, network, ridge, other, floor):
        self.day, self.network, self.ridge, self.other = day, network, ridge, other
        self.floor = floor
        self.counts = day.recording.counts[seen_bins("cue", day.train)].astype(np.float64)
        self.correlations = correlations(self.counts)
        self.model = fit_factors(self.counts, N_FACTORS, iterations=50)
        self.likelihood = log_likelihood(self.model, self.counts)

    def features(self, new):
        """The features of a later day, in the order of `FEATURES`."""
        bins = seen_bins("cue", new.train)
        counts = new.recording.counts[bins].astype(np.float64)
        spread = np.maximum(self.counts.std(axis=0), FLOOR)
        shift = np.mean(np.abs(counts.mean(axis=0) - self.counts.mean(axis=0)) / spread)
        change = np.mean(np.abs(correlations(counts) - self.correlations))
        target = reference("cue", self.day)
        view = rescaled("cue", new, target, "all", {"floor": self.floor})
        main, ridge, other = (
            decode("cue", d, view, new.train) for d in (self.network, self.ridge, self.other)
        )
        drop = self.likelihood - log_likelihood(self.model, view.counts[bins])
        return np.array([shift, change, 1 - r2(main, ridge), 1 - r2(main, other), drop])


def fit_predictor(features, scores, penalty=1.0):
    """Ridge regression on standardised features. Returns a function."""
    features, scores = np.asarray(features), np.asarray(scores)
    mean, spread = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-9)
    z = (features - mean) / spread
    gram = z.T @ z + penalty * np.eye(z.shape[1])
    weights = np.linalg.solve(gram, z.T @ (scores - scores.mean()))
    return lambda x: (np.asarray(x) - mean) / spread @ weights + scores.mean()


def follow(start, n_days, ask, scores, calibrated):
    """Days after `start`: calibrate when `ask(home, day)`, else keep the decoder.

    `scores[home, day]` is the score of the decoder of `home` on a day, and
    `calibrated[day]` that of a decoder fitted on the day. Returns the share of
    sessions without calibration and the mean R² lost against calibrating always.
    """
    home, asked, lost = start, 0, []
    for day in range(start + 1, n_days):
        if ask(home, day):
            home, asked = day, asked + 1
            lost.append(0.0)
        else:
            lost.append(calibrated[day] - scores[home, day])
    return 1 - asked / len(lost), float(np.mean(lost))
