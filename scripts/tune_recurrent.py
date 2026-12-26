"""Choose the settings of the recurrent decoder on the development days.

Like scripts/tune.py: fitted on the first 70 % of a day, scored on the rest.
Writes results/recurrent_settings.json and results/recurrent_tuning.csv.
"""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import RESULTS, write_csv

from bcidrift.evaluate import score
from bcidrift.recurrent import Recurrent
from bcidrift.sessions import session_set
from bcidrift.trials import load_day, split

GRID = {
    "units": [48, 96],
    "epochs": [40, 80],
    "dropout": [0.1, 0.3, 0.5],
    "decay": [0.03, 0.1, 0.3],
    "floor": [0.3, 1.0],
}


def scores_of_day(session):
    recording, trials = load_day(session)
    train, test = split(trials)
    return [
        score(Recurrent(**s).fit(recording, train), recording, test)["r2"] for s in combinations()
    ]


def combinations():
    return [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]


def main():
    days = session_set("dev")
    with ProcessPoolExecutor(4) as pool:
        scores = []
        for i, result in enumerate(pool.map(scores_of_day, days), 1):
            scores.append(result)
            print(f"{i}/{len(days)}", flush=True)
    mean = np.mean(scores, axis=0)
    write_csv(
        "recurrent_tuning.csv",
        [
            {"settings": json.dumps(s), "mean_r2": round(float(m), 4)}
            for s, m in zip(combinations(), mean, strict=True)
        ],
    )
    best = combinations()[int(np.argmax(mean))]
    (RESULTS / "recurrent_settings.json").write_text(json.dumps(best, indent=2) + "\n")
    print(best, f"mean R² {mean.max():.3f} on {len(days)} days")


if __name__ == "__main__":
    main()
