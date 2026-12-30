"""Rescaling the electrodes from the first trials of a day, or while it runs.

The old day gives the mean and spread that every electrode should have. It also
gives a prior: until enough bins of the new day are seen, the new day is assumed
to look like the old one. `bins` are the bins that are looked at, in time order.
Only spikes are read.
"""

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Reference:
    """Mean and spread of each electrode on the old day, in spikes per bin."""

    mean: np.ndarray
    spread: np.ndarray

    @classmethod
    def of(cls, counts):
        counts = counts.astype(np.float64)
        return cls(counts.mean(axis=0), counts.std(axis=0))


def _view(recording, reference, mean, square, floor):
    """The recording with the mean and mean square of its counts mapped to the old day."""
    spread = np.sqrt(np.maximum(square - mean**2, 0))
    gain = np.maximum(reference.spread, floor) / np.maximum(spread, floor)
    return replace(recording, counts=(recording.counts - mean) * gain + reference.mean)


def rescale_from(recording, bins, reference, prior, floor):
    """Rescale with fixed statistics. The old day counts for `prior` bins."""
    counts = recording.counts[bins].astype(np.float64)
    total = prior + len(bins)
    mean = (prior * reference.mean + counts.sum(axis=0)) / total
    old_square = reference.spread**2 + reference.mean**2
    square = (prior * old_square + (counts**2).sum(axis=0)) / total
    return _view(recording, reference, mean, square, floor)


@dataclass
class RunningSums:
    """Sums over the bins seen up to every bin of a recording.

    With a `half_life` in bins, older bins count less. The sums do not depend on
    the old day, so they can be shared by several old days.
    """

    weight: np.ndarray  # (time, 1)
    first: np.ndarray  # (time, electrodes)
    second: np.ndarray
    fade: np.ndarray  # (time, 1) what is left of the weight of the prior

    @classmethod
    def of(cls, recording, bins, half_life=None):
        counts = recording.counts.astype(np.float64)
        seen = np.zeros((len(counts), 1))
        seen[bins] = 1
        keep = 1.0 if half_life is None else 0.5 ** (1 / half_life)
        sums = [seen.copy(), counts * seen, counts**2 * seen]
        if keep == 1.0:
            sums = [np.cumsum(s, axis=0) for s in sums]
        else:
            for s in sums:
                for t in range(1, len(s)):
                    s[t] += s[t - 1] * (keep if seen[t, 0] else 1.0)
        return cls(*sums, fade=keep ** np.cumsum(seen, axis=0))


def rescale_running(recording, sums, reference, prior, floor):
    """Rescale every bin with what was seen up to and including that bin."""
    prior = prior * sums.fade
    total = prior + sums.weight
    if np.any(total <= 0):
        raise ValueError("a running estimate needs a prior before the first bin is seen")
    mean = (prior * reference.mean + sums.first) / total
    old_square = reference.spread**2 + reference.mean**2
    square = (prior * old_square + sums.second) / total
    return _view(recording, reference, mean, square, floor)
