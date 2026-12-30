"""Choose all settings of part 2 on the development days.

Centre-out settings come from the development days of part 1, random-target
settings from the four sessions set aside. Decoders are fitted on the first 70 %
of a day and scored on the rest, with the go cue and on the stream. Then the
prior and the memory of the rescaling are chosen for each decoder on the ordered
pairs of these days. Writes results/part2/settings.json and tuning.csv.
"""

import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from common import RESULTS, write_csv

from bcidrift.chain import (
    DEV_TRIALS,
    KINDS,
    TIMINGS,
    open_day,
    reference,
    rescaled,
    running_sums,
    scores,
)
from bcidrift.sessions import session_set
from bcidrift.settings import recurrent_settings, repair_settings

DEV_SETS = {"CO": "dev", "RT": "rt_dev"}
FIRST_TRIALS = [1, 5, 20]
NAMES = ("ridge", "kalman", "recurrent")

RIDGE = {"alpha": [30, 100, 300, 1000, 3000], "history": [8, 16, 24], "floor": [0.3, 1.0]}
KALMAN = {
    "lag": [1, 2, 3], "kinematics": [False, True], "shrink": [0.0, 0.3], "floor": [0.3, 1.0]
}  # fmt: skip
ANY_BINS = {"bins": ["trials", "all"]}
NETWORK = {"units": [48, 96], "epochs": [40, 80], "dropout": [0.3, 0.5], "decay": [0.1, 0.3]}
WINDOWS = {"length": [32, 64], "near": [True, False]} | ANY_BINS

FLOORS = [0.1, 0.3, 1.0, 3.0]
PRIORS = [0, 10, 30, 100, 300, 1000]
RUNNING_PRIORS = [30, 300, 3000]
HALF_LIVES = [None, 3000, 1000, 300, 100, 30]


def combinations(grid):
    return [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]


def scores_of_day(date_index, task, timing, name, candidates):
    session = session_set(DEV_SETS[task])[date_index]
    day = open_day(session, DEV_TRIALS if task == "RT" else None)
    results = []
    for settings in candidates:
        fixed = {} if name == "recurrent" else {"sqrt": False}
        decoder = KINDS[timing][name](**fixed, **settings).fit(day.recording, day.train)
        results.append(scores(timing, decoder, day.recording, day)["r2"])
    return results


def estimate_scores(date_index, task, timing, settings, variants):
    """R² of every decoder on the later days: (days, decoders, variants), where a
    variant is an (estimate, rescaling settings) pair."""
    days = [open_day(s, DEV_TRIALS if task == "RT" else None) for s in session_set(DEV_SETS[task])]
    old = days[date_index]
    decoders = [
        KINDS[timing][name](**settings[name]).fit(old.recording, old.train) for name in NAMES
    ]
    old_reference = reference(timing, old)
    results = []
    for new in days[date_index + 1 :]:
        sums = {h: running_sums(timing, new, h) for h in {v.get("half_life") for _, v in variants}}
        per_variant = []
        for estimate, values in variants:
            view = rescaled(
                timing, new, old_reference, estimate, values, sums[values.get("half_life")]
            )
            per_variant.append([scores(timing, d, view, new)["r2"] for d in decoders])
        results.append(np.transpose(per_variant).tolist())
    return results


def mapped(pool, job, n_days):
    """Results of `job` for every day. They are kept in results/cache, under a
    name made from all arguments, so an interrupted run can go on."""
    name = hashlib.sha256(repr((job.func.__name__, job.keywords, n_days)).encode()).hexdigest()
    path = RESULTS / "cache" / f"tune2_{name[:16]}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        result = json.dumps(list(pool.map(job, range(n_days))))
        path.write_text(result)
    return json.loads(path.read_text())


def best(rows, job, task, timing, subject, candidates, pool):
    """Score all candidates, note them, and return the best one."""
    n_days = len(session_set(DEV_SETS[task]))
    mean = np.mean(mapped(pool, job, n_days), axis=0)
    for settings, value in zip(candidates, mean, strict=True):
        rows.append(
            {"task": task, "timing": timing, "what": subject, "settings": json.dumps(settings),
             "mean_r2": round(float(value), 4)}
        )  # fmt: skip
    top = int(np.argmax(mean))
    print(task, timing, subject, candidates[top], round(float(mean[top]), 3), flush=True)
    return candidates[top]


def tune_rescaling(rows, task, timing, settings, floor, pool):
    """Floor, prior and memory of the rescaling, chosen for every decoder."""
    n_days = len(session_set(DEV_SETS[task]))

    def pairs_mean(variants):
        job = partial(
            estimate_scores, task=task, timing=timing, settings=settings, variants=variants
        )
        pairs = [r for rs in mapped(pool, job, n_days - 1) for r in rs]
        return np.mean(pairs, axis=0)  # (decoders, variants)

    def note(name, what, candidates, values):
        for candidate, value in zip(candidates, values, strict=True):
            rows.append(
                {"task": task, "timing": timing, "what": f"{name}, rescaling, {what}",
                 "settings": json.dumps(candidate), "mean_r2": round(float(value), 4)}
            )  # fmt: skip
        return candidates[int(np.argmax(values))]

    chosen = {name: {"floor": floor} for name in NAMES}
    if floor is None:
        candidates = [{"floor": f} for f in FLOORS]
        values = pairs_mean([("all", c) for c in candidates])
        for name, row in zip(NAMES, values, strict=True):
            chosen[name] = note(name, "all trials", candidates, row)
    # The floor hardly matters, so the rest is scored with the one of ridge regression.
    fixed = chosen["ridge"]
    candidates = [{"prior": p} for p in PRIORS]
    values = pairs_mean([(n, fixed | c) for c in candidates for n in FIRST_TRIALS])
    for name, row in zip(NAMES, values, strict=True):
        table = row.reshape(len(candidates), len(FIRST_TRIALS))
        for n, column in zip(FIRST_TRIALS, table.T, strict=True):
            note(name, f"first {n}", candidates, column)
        chosen[name] = chosen[name] | note(
            name, "mean over first trials", candidates, table.mean(axis=1)
        )
    candidates = [{"running_prior": p, "half_life": h} for p in RUNNING_PRIORS for h in HALF_LIVES]
    values = pairs_mean([("running", fixed | c) for c in candidates])
    for name, row in zip(NAMES, values, strict=True):
        chosen[name] = chosen[name] | note(name, "running", candidates, row)
        print(task, timing, name, chosen[name], round(float(row.max()), 3), flush=True)
    return chosen


def main():
    rows, chosen = [], {}
    with ProcessPoolExecutor(4) as pool:
        for task in DEV_SETS:
            chosen[task] = {}
            for timing in TIMINGS:
                stream = timing == "stream"
                picked = {}
                for name, grid in (("ridge", RIDGE), ("kalman", KALMAN), ("recurrent", NETWORK)):
                    candidates = combinations(grid | (ANY_BINS if stream else {}))
                    if name == "recurrent" and stream:
                        # The network of the go cue timing, with the windows chosen here.
                        base = chosen[task]["cue"]["recurrent"]
                        candidates = [base | w for w in combinations(WINDOWS)]
                    elif name == "recurrent" and task == "CO":
                        picked[name] = recurrent_settings()  # chosen in part 1 on these days
                        continue
                    elif name == "recurrent":
                        candidates = [c | {"floor": 1.0} for c in candidates]
                    job = partial(
                        scores_of_day, task=task, timing=timing, name=name, candidates=candidates
                    )
                    picked[name] = best(rows, job, task, timing, name, candidates, pool)
                    if name != "recurrent":
                        picked[name] = {"sqrt": False} | picked[name]
                part_one = repair_settings()["ridge"]["rescale"]["floor"]
                floor = part_one if (task, timing) == ("CO", "cue") else None
                picked["rescale"] = tune_rescaling(
                    rows, task, timing, picked, floor, pool)  # fmt: skip
                chosen[task][timing] = picked
    (RESULTS / "part2").mkdir(parents=True, exist_ok=True)
    write_csv("part2/tuning.csv", rows)
    (RESULTS / "part2" / "settings.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    main()
