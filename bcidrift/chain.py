"""The decoding chain of part 2: fit on one day, rescale another, score it.

There are two timings. "cue" gives the decoder the go cue of every trial, as in
part 1: it is reset there, and only the bins of trials are looked at for the
rescaling. On the "stream" it runs through the whole session, and every bin
since the start of the first trial counts. Both are scored on the same bins.
"""

from dataclasses import dataclass

import numpy as np

from bcidrift.causal import Reference, RunningSums, rescale_from, rescale_running
from bcidrift.data import Recording
from bcidrift.decoders import Kalman, trial_bins
from bcidrift.metrics import r2
from bcidrift.recurrent import Recurrent
from bcidrift.stream import StreamKalman, StreamRecurrent, StreamRidge, run_network
from bcidrift.trials import load_day, split

TIMINGS = ("cue", "stream")
KINDS = {
    "cue": {"ridge": StreamRidge, "kalman": Kalman, "recurrent": Recurrent},
    "stream": {"ridge": StreamRidge, "kalman": StreamKalman, "recurrent": StreamRecurrent},
}
LATE = 20  # the late trials are all after the first 20
DEV_TRIALS = 170  # the random-target sessions set aside are cut to the length of the others


@dataclass(frozen=True)
class Day:
    recording: Recording
    trials: np.ndarray

    @property
    def train(self):
        return split(self.trials)[0]

    @property
    def test(self):
        return split(self.trials)[1]


def open_day(session, most=None):
    recording, trials = load_day(session)
    return Day(recording, trials[:most])


def seen_bins(timing, trials):
    """The bins that a rescaling looks at while these trials are made."""
    if timing == "cue":
        return trial_bins(trials)
    return np.arange(trials[0, 0], trials[-1, 1])


def reference(timing, old):
    """What the electrodes looked like on the training part of the old day."""
    return Reference.of(old.recording.counts[seen_bins(timing, old.train)])


def running_sums(timing, day, half_life):
    return RunningSums.of(day.recording, seen_bins(timing, day.trials), half_life)


def rescaled(timing, new, old_reference, estimate, settings, sums=None):
    """The spikes of the new day after a rescaling.

    `estimate` is "nothing", "all" (all training trials, no prior: the method of
    part 1), "running", or a number of first trials.
    """
    if estimate == "nothing":
        return new.recording
    floor = settings["floor"]
    if estimate == "running":
        return rescale_running(
            new.recording, sums, old_reference, settings["running_prior"], floor
        )  # fmt: skip
    if estimate == "all":
        bins, prior = seen_bins(timing, new.train), 0
    else:
        bins, prior = seen_bins(timing, new.train[:estimate]), settings["prior"]
    return rescale_from(new.recording, bins, old_reference, prior, floor)


def decode(timing, decoder, view, trials):
    """Decoded velocity of every bin of the trials, one trial after another.

    On the stream the decoder starts at the first of `trials` and never stops.
    """
    # Ridge regression has no state, so both timings are the same for it.
    if timing == "cue" and not isinstance(decoder, StreamRidge):
        return decoder.predict(view, trials)
    first, end = trials[0, 0], trials[-1, 1]
    if isinstance(decoder, Recurrent):
        out = run_network(decoder, view, first, end)
    else:
        out = decoder.stream(view, first, end)
    return out[trial_bins(trials) - first]


def scores(timing, decoder, view, day):
    """R² on the test trials, and on all trials after the first `LATE`."""
    decoded = decode(timing, decoder, view, day.trials)
    true = day.recording.velocity[trial_bins(day.trials)]
    lengths = day.trials[:, 1] - day.trials[:, 0]
    test = lengths[: len(day.train)].sum()
    late = lengths[:LATE].sum()
    return {"r2": r2(true[test:], decoded[test:]), "r2_late": r2(true[late:], decoded[late:])}
