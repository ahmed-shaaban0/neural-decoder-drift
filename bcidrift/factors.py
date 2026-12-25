"""Factor analysis, and the alignment of two factor spaces on stable electrodes.

After Degenhart et al. (2020): x = mean + loadings z + noise, with standard
normal factors z and noise that is independent between electrodes.
"""

from dataclasses import dataclass

import numpy as np

NOISE_FLOOR = 0.01  # smallest noise variance, so that a silent electrode stays harmless
MIN_LOADING = 0.01  # electrodes with a shorter loading vector carry no information


@dataclass
class FactorAnalysis:
    mean: np.ndarray  # (electrodes,)
    loadings: np.ndarray  # (electrodes, factors)
    noise: np.ndarray  # (electrodes,) variances

    def to_factors(self):
        """Matrix that turns centred activity into the expected factors."""
        weighted = self.loadings / self.noise[:, None]
        precision = np.eye(self.loadings.shape[1]) + self.loadings.T @ weighted
        return np.linalg.solve(precision, weighted.T)

    def factors(self, activity):
        return (activity - self.mean) @ self.to_factors().T


def fit_factors(activity, n_factors, iterations=200, tolerance=1e-7):
    """Expectation maximisation on the covariance of `activity` (bins, electrodes)."""
    mean = activity.mean(axis=0)
    centred = activity - mean
    cov = centred.T @ centred / len(centred)
    values, vectors = np.linalg.eigh(cov)
    start = vectors[:, -n_factors:] * np.sqrt(np.maximum(values[-n_factors:], 0))
    noise = np.maximum(np.diag(cov) - np.sum(start**2, axis=1), NOISE_FLOOR)
    model = FactorAnalysis(mean, start, noise)
    for _ in range(iterations):
        beta = model.to_factors()
        cross = cov @ beta.T
        second = np.eye(n_factors) - beta @ model.loadings + beta @ cross
        loadings = np.linalg.solve(second, cross.T).T
        noise = np.maximum(np.diag(cov) - np.sum(loadings * cross, axis=1), NOISE_FLOOR)
        change = np.abs(loadings - model.loadings).max()
        model = FactorAnalysis(mean, loadings, noise)
        if change < tolerance:
            break
    return model


def procrustes(moving, target):
    """Orthogonal matrix O that brings `moving @ O` closest to `target`."""
    u, _, vt = np.linalg.svd(moving.T @ target)
    return u @ vt


def stable_electrodes(old, new, fraction):
    """Electrodes whose loadings agree best between two days.

    Starting from all informative electrodes, the two loading matrices are
    aligned and the electrode that fits worst is removed, until `fraction` of
    them is left (never fewer than the number of factors).
    """
    informative = (np.linalg.norm(old, axis=1) > MIN_LOADING) & (
        np.linalg.norm(new, axis=1) > MIN_LOADING
    )
    chosen = np.flatnonzero(informative)
    keep = max(int(round(fraction * len(chosen))), old.shape[1])
    while len(chosen) > keep:
        rotation = procrustes(new[chosen], old[chosen])
        misfit = np.linalg.norm(new[chosen] @ rotation - old[chosen], axis=1)
        chosen = np.delete(chosen, np.argmax(misfit))
    return chosen
