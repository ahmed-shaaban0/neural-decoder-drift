"""Decoders with the go cue and on the stream, rescaled from few trials.

For every ordered pair of days the decoder is fitted on the training trials of
the earlier day. The later day is rescaled with nothing, its first trials, a
running estimate, or all its training trials (the method of part 1). Both
timings and all three decoders are scored on the same bins. Writes
results/part2/causal.csv. Finished jobs are kept in results/cache.

`decoder` recurrent_cue on the stream is the network trained from the go cue on,
but run without it: how much does it need the start it was trained with?
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from functools import cache
from itertools import product

from common import RESULTS, write_csv

from bcidrift.chain import KINDS, TIMINGS, open_day, reference, rescaled, running_sums, scores
from bcidrift.sessions import SETS, session_set

RUNS = ["main", "second", "rt_c", "rt_m", "rt_t"]
SEEDS = [0, 1, 2]  # of the recurrent network
ESTIMATES = ["nothing", "1", "2", "5", "10", "20", "50", "running", "all"]
SAME_DAY = ["nothing", "running"]  # a rescaling must do no harm on the day itself
KEYS = ["set", "timing", "decoder", "estimate", "seed", "fit_date", "test_date"]


def settings_of(set_name):
    chosen = json.loads((RESULTS / "part2" / "settings.json").read_text())
    return chosen["CO" if set_name in SETS else "RT"]


def fit(timing, name, seed, old, settings):
    fixed = {"seed": seed} if name == "recurrent" else {}
    return KINDS[timing][name](**settings[timing][name], **fixed).fit(old.recording, old.train)


def view(timing, estimate, rescaling, old, new):
    """The later day after one of the rescalings."""
    sums = None
    if estimate == "running":
        sums = running_sums(timing, new, rescaling["half_life"])
    number = int(estimate) if estimate.isdigit() else estimate
    return rescaled(timing, new, reference(timing, old), number, rescaling, sums)


def compute(set_name, i, wanted=None):
    """All rows of the decoders fitted on day i, or only those whose key is in
    `wanted`, a set of (timing, decoder, estimate, seed, test date)."""
    sessions = session_set(set_name)
    settings = settings_of(set_name)
    old = open_day(sessions[i])
    fitted = cache(lambda timing, name, seed: fit(timing, name, seed, old, settings))
    runs = [(t, n, t, s) for t in TIMINGS for n in KINDS[t]
            for s in (SEEDS if n == "recurrent" else [0])]  # fmt: skip
    runs += [("stream", "recurrent_cue", "cue", s) for s in SEEDS]
    rows = []
    for j in range(i, len(sessions)):
        new = open_day(sessions[j])
        if not (new.recording.electrodes == old.recording.electrodes).all():
            raise ValueError("electrode labels differ between days")
        gap = date.fromisoformat(sessions[j].date) - date.fromisoformat(sessions[i].date)
        for timing, estimate in product(TIMINGS, ESTIMATES if j > i else SAME_DAY):
            views = {}  # decoders with the same rescaling settings share one
            for t, name, trained, seed in runs:
                key = timing, name, estimate, seed, sessions[j].date
                if t != timing or (wanted and key not in wanted):
                    continue
                kind = name.removesuffix("_cue")
                rescaling = settings[timing]["rescale"][kind]
                label = json.dumps(rescaling)
                if label not in views:
                    views[label] = view(timing, estimate, rescaling, old, new)
                result = scores(timing, fitted(trained, kind, seed), views[label], new)
                rows.append(
                    {
                        "set": set_name, "timing": timing, "decoder": name,
                        "estimate": estimate, "seed": seed, "fit_date": sessions[i].date,
                        "test_date": sessions[j].date, "days": gap.days,
                        "r2": round(result["r2"], 4), "r2_late": round(result["r2_late"], 4),
                    }
                )  # fmt: skip
    return rows


def job(set_name, i):
    label = hashlib.sha256(json.dumps(settings_of(set_name)).encode()).hexdigest()[:8]
    path = RESULTS / "cache" / f"causal_{set_name}_{i}_{label}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = compute(set_name, i)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=RUNS, help=f"any of {RUNS}, default all")
    sets = parser.parse_args().sets
    if not set(sets) <= set(RUNS):
        parser.error(f"choose from {RUNS}")
    jobs = [(s, i) for s in sets for i in range(len(session_set(s)))]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        running = [pool.submit(job, *args) for args in jobs]
        for done, future in enumerate(as_completed(running), 1):
            rows += future.result()
            print(f"{done}/{len(jobs)}", flush=True)
    if sets == RUNS:
        rows.sort(key=lambda r: [r[k] for k in KEYS])
        write_csv("part2/causal.csv", rows)


if __name__ == "__main__":
    main()
