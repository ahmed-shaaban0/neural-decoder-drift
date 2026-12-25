"""Repairs that use only unlabelled activity of the new day.

Every repair takes the old day with its labelled training trials and the new day
with unlabelled trials, of which only the spikes are read. It returns two views
(old, new): the decoder is fitted on the old view and reads the new view. The
labelled data of the old day may be used again, so a repair can change what the
decoder is fitted on. The views hold values that can be negative, so the
decoder must not take square roots.
"""

from dataclasses import replace

import numpy as np

from bcidrift.decoders import trial_bins
from bcidrift.factors import fit_factors, procrustes, stable_electrodes


def _activity(recording, trials):
    return recording.counts[trial_bins(trials)].astype(np.float64)


def nothing(old, train, new, unlabelled):
    return old, new


def rescale(old, train, new, unlabelled, floor):
    """Give every electrode of the new day the mean and spread of the old day.

    `floor` is the smallest spread in counts per bin. A large floor leaves only
    the shift of the mean.
    """
    before, after = _activity(old, train), _activity(new, unlabelled)
    gain = np.maximum(before.std(axis=0), floor) / np.maximum(after.std(axis=0), floor)
    counts = (new.counts - after.mean(axis=0)) * gain + before.mean(axis=0)
    return old, replace(new, counts=counts)


def _root(matrix, power):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, 1e-12) ** power) @ vectors.T


def coral(old, train, new, unlabelled, ridge):
    """Covariance alignment (Sun et al., 2016): whiten the new day, colour as the old.

    `ridge` is added to the variance of every electrode before both steps.
    """
    before, after = _activity(old, train), _activity(new, unlabelled)
    add = ridge * np.eye(before.shape[1])
    transform = _root(np.cov(after.T) + add, -0.5) @ _root(np.cov(before.T) + add, 0.5)
    counts = (new.counts - after.mean(axis=0)) @ transform + before.mean(axis=0)
    return old, replace(new, counts=counts)


def factors(old, train, new, unlabelled, n_factors, stable, floor=None):
    """Factor alignment with stable electrodes (Degenhart et al., 2020).

    Both views hold factors instead of electrodes. The factors of the new day
    are rotated onto those of the old day with the fraction `stable` of the
    electrodes whose loadings agree best. A rotation cannot undo a change of
    gain, so with a `floor` the new day is rescaled first.
    """
    if floor is not None:
        _, new = rescale(old, train, new, unlabelled, floor)
    first = fit_factors(_activity(old, train), n_factors)
    second = fit_factors(_activity(new, unlabelled), n_factors)
    chosen = stable_electrodes(first.loadings, second.loadings, stable)
    rotation = procrustes(second.loadings[chosen], first.loadings[chosen])
    return (
        replace(old, counts=first.factors(old.counts)),
        replace(new, counts=second.factors(new.counts) @ rotation),
    )


def _correlations(activity):
    spread = activity.std(axis=0)
    standard = (activity - activity.mean(axis=0)) / np.where(spread > 0, spread, 1)
    matrix = standard.T @ standard / len(activity)
    np.fill_diagonal(matrix, 0)
    return matrix


def _profile_change(first, second, score):
    """How much the correlations of each electrode with the others have changed."""
    if score == "difference":
        return np.abs(first - second).mean(axis=1)
    a = first - first.mean(axis=1, keepdims=True)
    b = second - second.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return 1 - np.sum(a * b, axis=1) / np.where(norm > 0, norm, 1)


def changed_electrodes(before, after, fraction, score):
    """Indices of the electrodes that changed, worst first.

    The worst one is removed and the others are scored again, until `fraction`
    of the electrodes that spike on either day is named. `before` and `after`
    are activity (bins, electrodes) of the two days.
    """
    alive = np.flatnonzero((before.std(axis=0) > 0) | (after.std(axis=0) > 0))
    first, second = _correlations(before), _correlations(after)
    found = []
    for _ in range(int(round(fraction * len(alive)))):
        block = np.ix_(alive, alive)
        worst = np.argmax(_profile_change(first[block], second[block], score))
        found.append(int(alive[worst]))
        alive = np.delete(alive, worst)
    return np.array(found, dtype=np.int64)


def drop(old, train, new, unlabelled, fraction, score, floor):
    """Remove the electrodes that changed, then rescale the others."""
    bad = changed_electrodes(_activity(old, train), _activity(new, unlabelled), fraction, score)
    keep = np.setdiff1d(np.arange(old.counts.shape[1]), bad)
    old, new = (
        replace(day, counts=day.counts[:, keep], electrodes=day.electrodes[keep])
        for day in (old, new)
    )
    return rescale(old, train, new, unlabelled, floor)


VIEWS = {"nothing": nothing, "rescale": rescale, "coral": coral, "factors": factors, "drop": drop}
