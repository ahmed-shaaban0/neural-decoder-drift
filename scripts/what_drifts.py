"""How the electrodes themselves change between days.

For every pair of days: the change of preferred direction, firing rate and
correlations with the other electrodes, the share of electrodes that have spikes on
one of the two days only, and whether the electrodes that the
dropping repair names without labels are the ones whose tuning changed. The row
with the same day compares its odd with its even trials, as a baseline.
Writes results/what_drifts.csv.
"""

import itertools

import numpy as np
from common import write_csv

from bcidrift import repairs
from bcidrift.data import BIN_S
from bcidrift.decoders import trial_bins
from bcidrift.sessions import session_set
from bcidrift.settings import repair_settings
from bcidrift.trials import load_day, split

LAG = 2  # bins from spikes to movement, as in the Kalman filter
MIN_RATE = 1.0  # spikes per second
MAX_HALF_DIFFERENCE = 45.0  # degrees between odd and even trials of a tuned electrode


def angle_between(first, second):
    """Degrees between the rows of two sets of 2-vectors."""
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    return np.degrees(np.abs(np.arctan2(cross, np.sum(first * second, axis=1))))


def tuning(recording, trials):
    """Preferred direction (electrodes, 2) and rate in spikes per second."""
    bins = trial_bins(trials)
    velocity = recording.velocity[bins].astype(np.float64)
    design = np.column_stack([np.ones(len(bins)), velocity])
    counts = recording.counts[bins - LAG].astype(np.float64)
    weights = np.linalg.lstsq(design, counts, rcond=None)[0]
    return weights[1:].T, recording.counts[bins].mean(axis=0) / BIN_S


def describe(recording, trials):
    odd, even = tuning(recording, trials[::2]), tuning(recording, trials[1::2])
    direction, rate = tuning(recording, trials)
    tuned = (rate > MIN_RATE) & (angle_between(odd[0], even[0]) < MAX_HALF_DIFFERENCE)
    activity = recording.counts[trial_bins(trials)].astype(np.float64)
    return {"direction": direction, "rate": rate, "tuned": tuned, "activity": activity}


def profile_change(first, second, active):
    """1 - correlation between the two correlation profiles of each electrode."""
    a, b = (repairs._correlations(x[:, active]) for x in (first, second))
    return repairs._profile_change(a, b, "profile")


def compare(first, second):
    both = first["tuned"] & second["tuned"]
    active = (first["rate"] > MIN_RATE) | (second["rate"] > MIN_RATE)
    steady = (first["rate"] > MIN_RATE) & (second["rate"] > MIN_RATE)
    turned = angle_between(first["direction"], second["direction"])
    ratio = np.log2((second["rate"][active] + 0.5) / (first["rate"][active] + 0.5))
    silent = [day["activity"].sum(axis=0) == 0 for day in (first, second)]
    return both, turned, {
        "active": int(active.sum()),
        "silent_on_one_day": round(
            float((silent[0] != silent[1]).sum() / (~silent[0] | ~silent[1]).sum()), 4
        ),
        "tuned_both": int(both.sum()),
        "direction_change_deg": round(float(np.median(turned[both])), 2),
        "rate_change_log2": round(float(np.median(np.abs(ratio))), 4),
        "profile_change": round(
            float(np.median(profile_change(first["activity"], second["activity"], steady))), 4
        ),
    }  # fmt: skip


def main():
    chosen = repair_settings()["ridge"]["drop"]
    rows = []
    for set_name in ("main", "second"):
        sessions = session_set(set_name)
        days = [load_day(s) for s in sessions]
        described = [describe(r, t) for r, t in days]
        for i, (recording, trials) in enumerate(days):
            halves = [describe(recording, trials[k::2]) for k in (0, 1)]
            values = compare(*halves)[2]
            rows.append(
                {"set": set_name, "fit_date": sessions[i].date, "test_date": sessions[i].date}
                | values
                | {"named_direction_change_deg": "", "other_direction_change_deg": ""}
            )
        for i, j in itertools.combinations(range(len(days)), 2):
            both, turned, values = compare(described[i], described[j])
            (old, old_trials), (new, new_trials) = days[i], days[j]
            before = old.counts[trial_bins(split(old_trials)[0])].astype(np.float64)
            after = new.counts[trial_bins(split(new_trials)[0])].astype(np.float64)
            named = np.zeros(old.counts.shape[1], dtype=bool)
            found = repairs.changed_electrodes(before, after, chosen["fraction"], chosen["score"])
            named[found] = True
            parts = {}
            for key, mask in (("named", named & both), ("other", ~named & both)):
                median = round(float(np.median(turned[mask])), 2) if mask.any() else ""
                parts[f"{key}_direction_change_deg"] = median
            rows.append(
                {"set": set_name, "fit_date": sessions[i].date, "test_date": sessions[j].date}
                | values
                | parts
            )
    write_csv("what_drifts.csv", rows)


if __name__ == "__main__":
    main()
