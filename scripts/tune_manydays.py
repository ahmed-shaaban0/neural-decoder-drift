"""Choose the settings for training on several days, on the development days.

A decoder is fitted on the k most recent days up to a last training day and
scored on the days 8 or more days after it, rescaled with all their training
trials, with the go cue. Writes results/part2/manydays_settings.json and
manydays_tuning.csv. The settings for one and for four days are chosen apart.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import cache
from itertools import product

import numpy as np
from causal import settings_of, view
from common import RESULTS, write_csv

from bcidrift.chain import KINDS, open_day, scores
from bcidrift.manydays import join
from bcidrift.sessions import session_set

COUNTS = [1, 4]
NETWORK = {"drop_electrodes": [0.0, 0.1, 0.2, 0.4], "epochs": [40, 80], "units": [96, 160]}
RIDGE = {"alpha": [300, 1000, 3000, 10000]}
GRIDS = {"recurrent": NETWORK, "ridge": RIDGE}
LEAST_DAYS = 8


def combinations(grid):
    return [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]


@cache
def days():
    return [open_day(s) for s in session_set("dev")]


def later_days(last):
    """Indices of the days LEAST_DAYS or more after day `last`."""
    dates = [date.fromisoformat(s.date) for s in session_set("dev")]
    return [j for j, d in enumerate(dates) if (d - dates[last]).days >= LEAST_DAYS]


def last_days():
    """Last training days that have max(COUNTS) days up to them and a later day."""
    return [i for i in range(max(COUNTS) - 1, len(session_set("dev"))) if later_days(i)]


def job(name, count, number, last):
    """R² on every later day of one candidate with one last training day."""
    settings = settings_of("dev")["cue"]
    candidate = combinations(GRIDS[name])[number]
    home = days()[last]
    recording, trials = join(
        "cue", days()[last - count + 1 : last + 1], home, settings["rescale"][name]["floor"]
    )
    decoder = KINDS["cue"][name](**settings[name] | candidate).fit(recording, trials)
    results = []
    for j in later_days(last):
        seen = view("cue", "all", settings["rescale"][name], home, days()[j])
        results.append(scores("cue", decoder, seen, days()[j])["r2"])
    return results


def main():
    rows, chosen = [], {}
    with ProcessPoolExecutor(4) as pool:
        for name, grid in GRIDS.items():
            chosen[name] = {}
            candidates = combinations(grid)
            for count in COUNTS:
                jobs = [
                    [pool.submit(job, name, count, n, i) for i in last_days()]
                    for n in range(len(candidates))
                ]
                means = [float(np.mean([r for f in part for r in f.result()])) for part in jobs]
                for candidate, mean in zip(candidates, means, strict=True):
                    rows.append(
                        {"decoder": name, "days_of_training": count,
                         "settings": json.dumps(candidate), "mean_r2": round(mean, 4)}
                    )  # fmt: skip
                top = int(np.argmax(means))
                chosen[name][str(count)] = candidates[top]
                print(name, count, candidates[top], round(means[top], 3), flush=True)
    write_csv("part2/manydays_tuning.csv", rows)
    (RESULTS / "part2" / "manydays_settings.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    main()
