"""All ordered pairs of days, and intervals that resample whole days."""

import numpy as np

from bcidrift.evaluate import score
from bcidrift.settings import decoder
from bcidrift.trials import split


def all_pairs(name, days):
    """Fit on the first part of each day, test on the last part of it and of later days.

    `days` is a list of (recording, trials) in time order.
    """
    electrodes = days[0][0].electrodes
    for recording, _ in days:
        if not np.array_equal(recording.electrodes, electrodes):
            raise ValueError("electrode labels differ between days")
    rows = []
    for i, (recording, trials) in enumerate(days):
        fitted = decoder(name).fit(recording, split(trials)[0])
        for j in range(i, len(days)):
            later, later_trials = days[j]
            rows.append((i, j, score(fitted, later, split(later_trials)[1])))
    return rows


def bootstrap_weights(first, second, n_days, draws=2000, seed=0):
    """Weight of every pair of days in every draw, (draws, pairs), summing to 1.

    Days are drawn with replacement, and a pair counts as often as the product
    of the draws of its two days, or as its day if both ends are the same day.
    Pairs that share a day are dependent, which this keeps. Draws that hold no
    pair are left out.
    """
    first, second = np.asarray(first), np.asarray(second)
    rng = np.random.default_rng(seed)
    drawn = rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=draws)
    weights = np.where(first == second, drawn[:, first], drawn[:, first] * drawn[:, second])
    total = weights.sum(axis=1)
    return weights[total > 0] / total[total > 0, None]


def bootstrap_mean(values, first, second, n_days, draws=2000, seed=0):
    """Mean over pairs of days and its 95 % interval."""
    values = np.asarray(values)
    means = bootstrap_weights(first, second, n_days, draws, seed) @ values
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def trials_worth(value, curve, trials):
    """Number of labelled trials at which a new decoder reaches `value`.

    `curve` is the score of the new decoder with `trials` labelled trials, read
    between its points on a logarithmic axis. Returns 0 below the first point
    and infinity above the last one.
    """
    curve = np.maximum.accumulate(curve)
    if value < curve[0]:
        return 0.0
    if value > curve[-1]:
        return float("inf")
    return float(np.exp(np.interp(value, curve, np.log(trials))))
