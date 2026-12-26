"""All repairs on all ordered pairs of days, with the settings frozen beforehand.

For every pair the decoder is fitted on the training trials of the earlier day,
adapted with the training trials of the later day (without their velocities,
except for the labelled ones) and scored on the last 30 % of the later day.
Writes results/pairs.csv. Finished jobs are kept in results/cache.

Controls: `shuffled` permutes the electrodes of the later day, so alignment has
to fail. `halves` fits on one half of the training trials of a day and adapts
with the other half, so alignment has to do no harm.
"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import date

import numpy as np
from common import RESULTS, write_csv

from bcidrift import repairs
from bcidrift.evaluate import score
from bcidrift.methods import UNLABELLED, new_decoder, with_prior, without_labels
from bcidrift.recurrent import Recurrent
from bcidrift.sessions import session_set
from bcidrift.settings import (
    DECODERS,
    LABELLED,
    decoder,
    frozen_settings,
    recurrent_settings,
    repair_settings,
)
from bcidrift.trials import load_day, split

RUNS = [("main", True), ("main", False), ("second", True)]
SEEDS = [0, 1, 2]  # of the recurrent decoder
SHUFFLE_SEED = 0
CONTROL_METHODS = ["nothing", "rescale", "coral", "factors", "drop"]


def job(set_name, rescale, i):
    """Everything that starts from day i: itself, and every later day."""
    path = RESULTS / "cache" / f"experiments_{set_name}_{int(rescale)}_{i}.json"
    if path.exists():
        return json.loads(path.read_text())
    sessions = session_set(set_name)
    days = [load_day(s, rescale) for s in sessions]
    old, old_trials = days[i]
    train = split(old_trials)[0]
    settings, chosen = frozen_settings(), repair_settings()
    rows = []

    def add(j, control, name, method, fitted, test, labelled=0, used=0, seed=0):
        result = score(*fitted, test)
        rows.append(
            {
                "set": set_name,
                "rescaled": int(rescale),
                "control": control,
                "decoder": name,
                "method": method,
                "labelled": labelled,
                "used": used,
                "seed": seed,
                "fit_date": "" if method == "new" else sessions[i].date,
                "test_date": sessions[j].date,
                "days": (
                    date.fromisoformat(sessions[j].date) - date.fromisoformat(sessions[i].date)
                ).days,
                "r2": round(result["r2"], 4),
                "angle_deg": round(result["angle_deg"], 2),
            }
        )

    # A new decoder from the labelled trials of day i alone.
    test = split(old_trials)[1]
    for name, kind in DECODERS.items():
        for n in LABELLED:
            best = settings[name] | chosen[name]["new"][str(n)]
            fitted = new_decoder(lambda b=best, k=kind: k(**b), old, train[:n])
            add(i, "none", name, "new", fitted, test, n, len(train[:n]))

    # Controls within day i.
    half = len(train) // 2
    for name in DECODERS:
        make = lambda n=name: decoder(n)  # noqa: E731
        for method in UNLABELLED:
            kwargs = chosen[name].get(method, {})
            fitted = without_labels(
                method, make, old, train[:half], old, train[half:], **kwargs)  # fmt: skip
            add(i, "halves", name, method, fitted, test)

    networks = [Recurrent(**recurrent_settings(), seed=s).fit(old, train) for s in SEEDS]
    order = np.random.default_rng(SHUFFLE_SEED + i).permutation(old.counts.shape[1])
    for j in range(i, len(days)):
        new, new_trials = days[j]
        unlabelled, test = split(new_trials)
        views = {"nothing": new}
        if j > i:
            views["rescale"] = repairs.rescale(
                old, train, new, unlabelled, chosen["ridge"]["rescale"]["floor"])[1]  # fmt: skip
            views["coral"] = repairs.coral(
                old, train, new, unlabelled, chosen["ridge"]["coral"]["ridge"])[1]  # fmt: skip
        for method, view in views.items():
            for seed, network in zip(SEEDS, networks, strict=True):
                add(j, "none", "recurrent", method, (network, view), test, seed=seed)
        for name in DECODERS:
            make = lambda n=name: decoder(n)  # noqa: E731
            if j == i:
                add(j, "none", name, "nothing", (make().fit(old, train), new), test)
                continue
            for method in UNLABELLED:
                kwargs = chosen[name].get(method, {})
                fitted = without_labels(method, make, old, train, new, unlabelled, **kwargs)
                add(j, "none", name, method, fitted, test)
            for n in LABELLED:
                labelled = unlabelled[:n]
                fitted = with_prior(
                    make, old, train, new, unlabelled, labelled,
                    **chosen[name]["prior"][str(n)])  # fmt: skip
                add(j, "none", name, "prior", fitted, test, n, len(labelled))
            shuffled = replace(new, counts=new.counts[:, order])
            for method in CONTROL_METHODS:
                kwargs = chosen[name].get(method, {})
                fitted = without_labels(method, make, old, train, shuffled, unlabelled, **kwargs)
                add(j, "shuffled", name, method, fitted, test)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def main():
    jobs = [(s, r, i) for s, r in RUNS for i in range(len(session_set(s)))]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        running = [pool.submit(job, *args) for args in jobs]
        for done, future in enumerate(as_completed(running), 1):
            rows += future.result()
            print(f"{done}/{len(jobs)}", flush=True)
    order = ["set", "rescaled", "control", "decoder", "method", "labelled", "seed"]
    rows.sort(key=lambda r: [r[k] for k in order] + [r["fit_date"], r["test_date"]])
    write_csv("pairs.csv", rows)
    info = {
        "decoders": frozen_settings(),
        "repairs": repair_settings(),
        "recurrent": recurrent_settings(),
        "recurrent_seeds": SEEDS,
        "shuffle_seed": SHUFFLE_SEED,
    }
    (RESULTS / "pairs_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
