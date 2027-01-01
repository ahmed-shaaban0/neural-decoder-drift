"""Chains of days with a decoder that recalibrates itself.

`tune` compares the variants on the development days and stores the best one of
each decoder. `run` scores it in monkeys C and M beside two decoders that never
change. Writes results/part2/chains_tuning.csv, chains_settings.json and chains.csv.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import cache
from itertools import product

import numpy as np
from common import RESULTS, write_csv
from many_days import chosen_settings, model_settings

from bcidrift.chain import KINDS, open_day, scores
from bcidrift.manydays import join
from bcidrift.selfcal import LABELS, Chain
from bcidrift.sessions import session_set

SEEDS = [0, 1, 2]
MANY = 4  # training days of the fixed decoder that ends the comparison
VARIANTS = list(product(LABELS, [True, False], [None, 0.5]))  # labels, anchor, limit
SETTINGS = RESULTS / "part2" / "chains_settings.json"


@cache
def day(set_name, i):
    return open_day(session_set(set_name)[i])


def fitter(set_name, name, k, seed):
    settings, rescaling = model_settings(set_name, "cue", name, "latest", k)
    if name == "recurrent":
        dropped = chosen_settings()["recurrent"]["1" if k == 1 else "4"]["drop_electrodes"]
        settings = settings | {"seed": seed, "drop_electrodes": dropped}
    kind = KINDS["cue"][name]
    return lambda r, t: kind(**settings).fit(r, t), rescaling["floor"]


def row(set_name, name, method, seed, start, i, value, variant=("", "", "")):
    dates = [s.date for s in session_set(set_name)]
    gap = date.fromisoformat(dates[i]) - date.fromisoformat(dates[start])
    return {
        "set": set_name, "decoder": name, "method": method, "seed": seed,
        "labels": variant[0], "anchor": variant[1], "limit": variant[2],
        "start": dates[start], "test_date": dates[i], "days": gap.days,
        "r2": round(value, 4),
    }  # fmt: skip


def self_chain(set_name, name, variant, seed, start):
    labels, anchor, limit = variant
    fit, floor = fitter(set_name, name, 1, seed)
    chain = Chain(fit, day(set_name, start), floor, labels, anchor, limit)
    rows = []
    for i in range(start + 1, len(session_set(set_name))):
        new = day(set_name, i)
        chain.update(new)
        value = scores("cue", chain.decoder, chain.view(new), new)["r2"]
        rows.append(row(set_name, name, "self", seed, start, i, value, variant))
    return rows


def fixed(set_name, name, seed, start):
    """The first decoder of a chain, and one of the last `MANY` days up to it."""
    rows = []
    for method, k in (("fixed", 1), ("fixed_many", MANY)):
        if start < k - 1:
            continue
        fit, floor = fitter(set_name, name, k, seed)
        home = day(set_name, start)
        used = [day(set_name, i) for i in range(start - k + 1, start + 1)]
        decoder = fit(*join("cue", used, home, floor))
        chain = Chain(lambda r, t, d=decoder: d, home, floor)
        for i in range(start + 1, len(session_set(set_name))):
            new = day(set_name, i)
            value = scores("cue", decoder, chain.view(new), new)["r2"]
            rows.append(row(set_name, name, method, seed, start, i, value))
    return rows


def run_job(job):
    function, *args = job
    return function(*args)


def run_all(jobs):
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for done, result in enumerate(pool.map(run_job, jobs), 1):
            rows += result
            if done % 10 == 0:
                print(f"{done}/{len(jobs)}", flush=True)
    return rows


def tune():
    starts = range(len(session_set("dev")) - 1)
    rows = run_all(
        [(self_chain, "dev", n, v, 0, s) for n in ("ridge", "recurrent")
         for v in VARIANTS for s in starts]
    )  # fmt: skip
    table, best = [], {}
    for name, (labels, anchor, limit) in product(("ridge", "recurrent"), VARIANTS):
        values = [
            r["r2"] for r in rows
            if (r["decoder"], r["labels"], r["anchor"], r["limit"]) == (name, labels, anchor, limit)
            and r["days"] <= 14
        ]  # fmt: skip
        score = round(float(np.mean(values)), 4)
        table.append(
            {"decoder": name, "labels": labels, "anchor": anchor, "limit": limit, "r2": score}
        )
        if name not in best or score > best[name][0]:
            best[name] = score, [labels, anchor, limit]
    write_csv("part2/chains_tuning.csv", table)
    SETTINGS.write_text(json.dumps({k: v[1] for k, v in best.items()}, indent=2) + "\n")
    print(table, best)


def run():
    chosen = json.loads(SETTINGS.read_text())
    jobs = []
    for set_name, name in product(("main", "second"), ("ridge", "recurrent")):
        for seed, start in product(
            SEEDS if name == "recurrent" else [0], range(len(session_set(set_name)) - 1)
        ):
            jobs.append((self_chain, set_name, name, tuple(chosen[name]), seed, start))
            jobs.append((fixed, set_name, name, seed, start))
    rows = run_all(jobs)
    rows.sort(
        key=lambda r: [str(r[k]) for k in ("set", "decoder", "method", "seed", "start", "days")]
    )
    write_csv("part2/chains.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["tune", "run"])
    {"tune": tune, "run": run}[parser.parse_args().step]()
