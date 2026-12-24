"""Score a fitted decoder on the trials of a day."""

from bcidrift.decoders import trial_bins
from bcidrift.metrics import angle_error, r2


def score(decoder, recording, trials):
    true = recording.velocity[trial_bins(trials)]
    decoded = decoder.predict(recording, trials)
    return {"r2": r2(true, decoded), "angle_deg": angle_error(true, decoded, trials)}
