"""Choose the settings of the repairs and of recalibration on the development days.

Every repair is fitted on every ordered pair of development days, adapted with
the training trials of the later day and scored on its remaining trials. A new
decoder on labelled trials only is tuned on the single days. Recalibration is
tuned for every number of labelled trials. The settings with the best mean R²
go to results/repair_settings.json, all scores to results/repair_tuning.csv.
Finished jobs are kept in results/cache, so the script can resume.
"""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from common import RESULTS, write_csv

from bcidrift.evaluate import score
from bcidrift.methods import new_decoder, with_prior, without_labels
from bcidrift.sessions import session_set
from bcidrift.settings import DECODERS, LABELLED, decoder, frozen_settings
from bcidrift.trials import load_day, split

FLOORS = [0.1, 1.0]


def grid(**values):
    return [dict(zip(values, v, strict=True)) for v in itertools.product(*values.values())]


def alignments():
    return [{"align": False, "floor": 1.0}] + [{"align": True, "floor": f} for f in FLOORS]


def repair_grid(method, name):
    if method == "rescale":
        return grid(floor=[0.01, 0.1, 0.3, 1.0])
    if method == "coral":
        return grid(ridge=[0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    if method == "factors":
        return grid(
            n_factors=[6, 10, 15, 20, 30], stable=[0.5, 0.7, 0.9, 1.0], floor=[None, 0.1, 1.0]
        )
    if method == "drop":
        return grid(
            fraction=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5], score=["profile", "difference"], floor=FLOORS
        )
    if method == "self_training":
        return [
            s | a
            for s in grid(rounds=[1, 2, 4], strength=[30, 100, 1000, 10000, 100000])
            for a in alignments()
        ]
    if method == "prior":
        strengths = [100, 300, 1000, 3000, 10000, 30000, 100000]
        return [{"strength": s} | a for s in strengths for a in alignments()]
    raise ValueError(method)


def new_grid(name):
    if name == "ridge":
        return grid(alpha=[30, 100, 300, 1000, 3000, 10000, 30000], floor=[0.1, 0.3, 1.0, 3.0])
    return grid(shrink=[0.0, 0.1, 0.3, 0.5, 0.7, 0.9], floor=[0.01, 0.1, 1.0, 3.0])


METHODS = ["rescale", "coral", "factors", "drop", "self_training", "prior"]


def job(name, method, i, j):
    """Scores of one grid on one pair of days (or one day, for a new decoder)."""
    path = RESULTS / "cache" / f"tune_{name}_{method}_{i}_{j}.json"
    if path.exists():
        return json.loads(path.read_text())
    sessions = session_set("dev")
    new, new_trials = load_day(sessions[j])
    train, test = split(new_trials)
    rows = []

    def add(settings, trials, fitted):
        rows.append([json.dumps(settings), trials, score(*fitted, test)["r2"]])

    if method == "new":
        base = frozen_settings()[name]
        for n in LABELLED:
            for settings in new_grid(name):
                make = lambda s=settings: DECODERS[name](**base | s)  # noqa: E731
                add(settings, n, new_decoder(make, new, train[:n]))
    else:
        old, old_trials = load_day(sessions[i])
        old_train = split(old_trials)[0]
        make = lambda: decoder(name)  # noqa: E731
        for settings in repair_grid(method, name):
            if method == "prior":
                for n in LABELLED:
                    add(settings, n, with_prior(
                        make, old, old_train, new, train, train[:n], **settings))  # fmt: skip
            else:
                add(settings, 0, without_labels(
                    method, make, old, old_train, new, train, **settings))  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def main():
    n_days = len(session_set("dev"))
    jobs = [(name, "new", j, j) for name in DECODERS for j in range(n_days)]
    jobs += [
        (name, method, i, j)
        for name in DECODERS
        for method in METHODS
        for i, j in itertools.combinations(range(n_days), 2)
    ]
    scores = {}
    with ProcessPoolExecutor(4) as pool:
        running = {pool.submit(job, *args): args for args in jobs}
        for done, future in enumerate(as_completed(running), 1):
            name, method = running[future][:2]
            for settings, n, value in future.result():
                scores.setdefault((name, method, n, settings), []).append(value)
            if done % 50 == 0:
                print(f"{done}/{len(jobs)}", flush=True)

    rows = [
        {
            "decoder": name,
            "method": method,
            "trials": n,
            "settings": settings,
            "mean_r2": round(float(np.mean(values)), 4),
        }
        for (name, method, n, settings), values in sorted(scores.items())
    ]
    write_csv("repair_tuning.csv", rows)
    chosen = {}
    for name in DECODERS:
        for method in ["new", *METHODS]:
            for n in sorted({r["trials"] for r in rows}):
                group = [
                    r for r in rows if (r["decoder"], r["method"], r["trials"]) == (name, method, n)
                ]
                if not group:
                    continue
                best = max(group, key=lambda r: r["mean_r2"])
                entry = chosen.setdefault(name, {})
                if n:
                    entry.setdefault(method, {})[str(n)] = json.loads(best["settings"])
                else:
                    entry[method] = json.loads(best["settings"])
                print(name, method, n, best["settings"], best["mean_r2"])
    (RESULTS / "repair_settings.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    main()
