"""Training data from several days, each rescaled to one of them.

The days are joined into one recording, so that any decoder of this package can
be fitted on it. Of each day only the stretch of its training trials is taken.
"""

from dataclasses import replace

import numpy as np

from bcidrift.chain import reference, rescaled

MARGIN = 32  # bins kept before the first trial of a day, for histories and warm-ups


def join(timing, days, home, floor, number=None):
    """The training trials of `days` as one recording and its trials.

    Every day but `home` is rescaled to the electrodes of `home`, with the mean
    and spread of all its training bins. `number` trials of each day are taken,
    by default all training trials.
    """
    target = reference(timing, home)
    counts, velocity, trials = [], [], []
    length = 0
    for day in days:
        chosen = day.train[:number]
        start = max(chosen[0, 0] - MARGIN, 0)
        end = chosen[-1, 1]
        view = day.recording
        if day is not home:
            view = rescaled(timing, day, target, "all", {"floor": floor})
        counts.append(view.counts[start:end])
        velocity.append(day.recording.velocity[start:end])
        trials.append(chosen - start + length)
        length += end - start
        if not (day.recording.electrodes == home.recording.electrodes).all():
            raise ValueError("electrode labels differ between days")
    joined = replace(
        home.recording,
        counts=np.concatenate(counts),
        velocity=np.concatenate(velocity),
    )
    return joined, np.concatenate(trials)
