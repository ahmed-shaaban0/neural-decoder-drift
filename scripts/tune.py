"""Choose the decoder settings on the development days.

Every combination is fitted on the first 70 % of the trials of a day and scored
on the rest of that day. The combination with the best mean R² is written to
results/settings.json, all scores to results/tuning.csv. Settings within 0.001
of the best count as equal, and the one with the largest floor is taken, because
it protects nearly silent electrodes on other days.
"""

import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from bcidrift.decoders import Kalman, Ridge
from bcidrift.evaluate import score
from bcidrift.sessions import ROOT, session_set
from bcidrift.trials import load_day, split

TIE = 0.001
DECODERS = {"ridge": Ridge, "kalman": Kalman}
GRIDS = {
    "ridge": {
        "alpha": [30, 100, 300, 1000, 3000, 10000, 30000],
        "sqrt": [False, True],
        "floor": [0.1, 0.3, 1.0],
    },
    "kalman": {
        "lag": [0, 1, 2, 3, 4],
        "kinematics": [False, True],
        "shrink": [0.0, 0.1, 0.3, 0.5, 0.7, 0.9],
        "sqrt": [False, True],
        "floor": [0.1, 0.3, 1.0],
    },
}


def combinations(grid):
    return [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]


def scores_of_day(session, name):
    recording, trials = load_day(session)
    train, test = split(trials)
    return [
        score(DECODERS[name](**settings).fit(recording, train), recording, test)["r2"]
        for settings in combinations(GRIDS[name])
    ]


def main():
    days = session_set("dev")
    chosen, rows = {}, []
    with ProcessPoolExecutor(4) as pool:
        for name, grid in GRIDS.items():
            scores = np.array(list(pool.map(partial(scores_of_day, name=name), days)))
            mean = scores.mean(axis=0)
            settings = combinations(grid)
            equal = np.flatnonzero(mean >= mean.max() - TIE)
            best = max(equal, key=lambda i: (settings[i]["floor"], mean[i]))
            chosen[name] = settings[best]
            rows += [
                {"decoder": name, "settings": json.dumps(s), "mean_r2": round(float(m), 4)}
                for s, m in zip(settings, mean, strict=True)
            ]
            print(name, chosen[name], f"mean R² {mean[best]:.3f} on {len(days)} days")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with open(results / "tuning.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (results / "settings.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    main()
