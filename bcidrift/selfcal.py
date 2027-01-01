"""A decoder that recalibrates itself, day after day, on its own output.

The chain starts with a decoder fitted on the labelled training trials of one
day. On every later day the current decoder decodes the training trials of that
day, its output becomes their label, and a new decoder is fitted on them. The
velocity of a later day is never read.
"""

from dataclasses import dataclass, replace

import numpy as np

from bcidrift.chain import Day, decode, reference, rescaled
from bcidrift.decoders import trial_bins
from bcidrift.manydays import join
from bcidrift.metrics import r2

LABELS = ("output", "direction")


def straighten(velocity, trials):
    """Turn every bin of a trial to the direction of the whole decoded reach.

    The speed of each bin is kept. The target is not known: it is guessed from
    where the decoded cursor ends up.
    """
    out, start = velocity.copy(), 0
    for first, end in trials:
        part = slice(start, start + end - first)
        total = velocity[part].sum(axis=0)
        length = np.linalg.norm(total)
        if length > 0:
            speed = np.linalg.norm(velocity[part], axis=1, keepdims=True)
            out[part] = speed * total / length
        start += end - first
    return out


def pseudo_day(day, decoded):
    """The day with `decoded` as the velocity of its training trials, NaN elsewhere."""
    velocity = np.full_like(day.recording.velocity, np.nan)
    velocity[trial_bins(day.train)] = decoded
    return Day(replace(day.recording, velocity=velocity), day.trials)


@dataclass
class Chain:
    """`fit(recording, trials)` returns a fitted decoder.

    With `anchor` the labelled trials of the first day stay in every training
    set. With a `limit` a day is not learned from when the current decoder agrees
    with the first one by an R² below it on the training trials of that day.
    """

    fit: object
    home: Day
    floor: float
    labels: str = "output"
    anchor: bool = True
    limit: float | None = None

    def __post_init__(self):
        if self.labels not in LABELS:
            raise ValueError(f"unknown labels: {self.labels}")
        self.first = self.decoder = self.fit(self.home.recording, self.home.train)

    def view(self, day):
        """The day rescaled to the first one, from its training spikes."""
        target = reference("cue", self.home)
        return rescaled("cue", day, target, "all", {"floor": self.floor})

    def update(self, day):
        """Learn from one later day. Returns False if the day was rejected."""
        seen = self.view(day)
        decoded = decode("cue", self.decoder, seen, day.train)
        if self.limit is not None:
            if r2(decode("cue", self.first, seen, day.train), decoded) < self.limit:
                return False
        if self.labels == "direction":
            decoded = straighten(decoded, day.train)
        new = pseudo_day(day, decoded)
        if self.anchor:
            recording, trials = join("cue", [self.home, new], self.home, self.floor)
        else:
            recording, trials = join("cue", [new], self.home, self.floor)
        self.decoder = self.fit(recording, trials)
        return True
