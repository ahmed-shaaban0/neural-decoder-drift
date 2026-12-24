"""How good a decoded velocity is."""

import numpy as np


def r2(true, decoded):
    """Fraction of the velocity variance explained, both axes pooled.

    Negative when the decoder is worse than the mean velocity of the test data.
    """
    error = np.sum((true - decoded) ** 2)
    total = np.sum((true - true.mean(axis=0)) ** 2)
    return float(1 - error / total)


def angle_error(true, decoded, trials):
    """Median angle in degrees between true and decoded reach direction.

    The direction of a trial is the direction of its summed velocity. `true`
    and `decoded` hold the bins of the trials one after another.
    """
    ends = np.cumsum([b - a for a, b in trials])[:-1]
    angles = []
    for t, d in zip(np.split(true, ends), np.split(decoded, ends), strict=True):
        t, d = t.sum(axis=0), d.sum(axis=0)
        cross = t[0] * d[1] - t[1] * d[0]
        angles.append(np.degrees(np.abs(np.arctan2(cross, t @ d))))
    return float(np.median(angles))
