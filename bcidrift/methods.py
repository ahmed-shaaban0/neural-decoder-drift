"""Fit a decoder for a new day, with or without labelled trials from it.

Every function returns (decoder, view): `decoder.predict(view, trials)` gives
the velocity of the new day. `make` returns a new, unfitted decoder.
"""

from dataclasses import replace

from bcidrift import repairs
from bcidrift.decoders import trial_bins

UNLABELLED = ("nothing", "rescale", "coral", "factors", "self_training", "drop")


def self_training(make, old, train, new, unlabelled, rounds, strength, align, floor):
    """Fit again on the new day with the decoder's own output as the velocity.

    The old decoder is the prior of every round. With `align` the new day is
    rescaled first.
    """
    if align:
        _, new = repairs.rescale(old, train, new, unlabelled, floor)
    prior = decoder = make().fit(old, train)
    for _ in range(rounds):
        velocity = new.velocity.copy()
        velocity[trial_bins(unlabelled)] = decoder.predict(new, unlabelled)
        guessed = replace(new, velocity=velocity)
        decoder = make().fit(guessed, unlabelled, prior, strength)
    return decoder, new


def without_labels(method, make, old, train, new, unlabelled, **settings):
    """One of the repairs named in UNLABELLED."""
    if method == "self_training":
        return self_training(make, old, train, new, unlabelled, **settings)
    old_view, new_view = repairs.VIEWS[method](old, train, new, unlabelled, **settings)
    return make().fit(old_view, train), new_view


def new_decoder(make, new, labelled):
    """Recalibration from scratch: only the labelled trials of the new day."""
    return make().fit(new, labelled), new


def with_prior(make, old, train, new, unlabelled, labelled, strength, align, floor):
    """Recalibration with the old decoder as a prior.

    With `align` the new day is first rescaled with its unlabelled activity.
    """
    prior = make().fit(old, train)
    if align:
        _, new = repairs.rescale(old, train, new, unlabelled, floor)
    return make().fit(new, labelled, prior, strength), new
