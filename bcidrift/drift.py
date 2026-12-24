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


def bootstrap_mean(values, first, second, n_days, draws=2000, seed=0):
    """Mean over pairs of days and its 95 % interval.

    Days are drawn with replacement, and a pair counts as often as the product
    of the draws of its two days, or as its day if both ends are the same day.
    Pairs that share a day are dependent, which this keeps.
    """
    values, first, second = map(np.asarray, (values, first, second))
    rng = np.random.default_rng(seed)
    drawn = rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=draws)
    weights = np.where(first == second, drawn[:, first], drawn[:, first] * drawn[:, second])
    total = weights.sum(axis=1)
    means = (weights[total > 0] @ values) / total[total > 0]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)
