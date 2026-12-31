"""Fit on several days and score on the days that follow.

For every last training day, ridge regression and the recurrent network are
fitted on the k most recent days up to it, each rescaled to that day. All k are
scored on the same later days, rescaled without labels. Controls: as many trials
as one day has, taken in equal parts from k days, and k days drawn at random from
all days but the test day. The controls and the stream are run on the centre-out
sets only, to keep the computing short. For comparison, ridge regression is fitted on the
labelled trials of the test day itself. Writes results/part2/many_days.csv.
Finished jobs are kept in results/cache.

`training` is "latest", "same_count", "random" or "new_day". `dropped` is the
share of electrodes left out in training. Rows of "random" have no last day.
"""

import argparse
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from functools import cache

from causal import SEEDS, settings_of, view
from common import RESULTS, write_csv

from bcidrift.chain import KINDS, TIMINGS, open_day, scores
from bcidrift.manydays import join
from bcidrift.sessions import SETS, session_set

RUNS = ["main", "second", "rt_c", "rt_m", "rt_t"]
LABELLED = 160  # trials of the new day in the comparison of H7
DRAW_SEED = 0
OTHER_DROP = 0.2  # share for the network of most days, if the chosen one is 0
KEYS = ["set", "timing", "decoder", "training", "k", "dropped", "estimate", "seed",
        "last_date", "test_date"]  # fmt: skip


def counts_of(set_name):
    """Numbers of training days. Sets of six days leave none to test after six."""
    return [1, 2, 4, 6] if len(session_set(set_name)) > 6 else [1, 2, 4]


@cache
def day(set_name, i):
    return open_day(session_set(set_name)[i])


def chosen_settings():
    return json.loads((RESULTS / "part2" / "manydays_settings.json").read_text())


def model_settings(set_name, timing, name, training, k):
    """The settings of part 2 with those chosen for one or for several days.

    "same_count" has as many trials as one day, so it is trained like one day.
    """
    base = settings_of(set_name)[timing]
    one = k == 1 or training == "same_count"
    chosen = chosen_settings()[name]["1" if one else "4"]
    return base[name] | chosen, base["rescale"][name]


def variants(set_name, timing):
    """(decoder, training, k, share of electrodes left out) of one last day."""
    counts = counts_of(set_name)
    most = counts[-1]
    if timing == "stream":
        counts = [1, most]
    chosen = chosen_settings()["recurrent"]
    for k in counts:
        yield "ridge", "latest", k, 0.0
        yield "recurrent", "latest", k, chosen["1" if k == 1 else "4"]["drop_electrodes"]
    if timing == "cue" and set_name in SETS:
        for k in counts[1:]:
            yield "ridge", "same_count", k, 0.0
            yield "recurrent", "same_count", k, chosen["1"]["drop_electrodes"]
        # What leaving electrodes out changes, for one day and for the most days.
        for k in (1, most):
            drop = chosen["1" if k == 1 else "4"]["drop_electrodes"]
            yield "recurrent", "latest", k, 0.0 if drop else OTHER_DROP


def fit(set_name, timing, name, training, k, dropped, seed, recording, trials):
    settings, rescaling = model_settings(set_name, timing, name, training, k)
    if name == "recurrent":
        settings = settings | {"seed": seed, "drop_electrodes": dropped}
    return KINDS[timing][name](**settings).fit(recording, trials), rescaling


def row(set_name, timing, name, training, k, dropped, estimate, seed, last, test, value):
    dates = [s.date for s in session_set(set_name)]
    gap = None
    if last is not None:
        gap = (date.fromisoformat(dates[test]) - date.fromisoformat(dates[last])).days
    return {
        "set": set_name, "timing": timing, "decoder": name, "training": training, "k": k,
        "dropped": dropped, "estimate": estimate, "seed": seed,
        "last_date": "" if last is None else dates[last], "test_date": dates[test],
        "days": "" if gap is None else gap, "r2": round(value, 4),
    }  # fmt: skip


def score_views(set_name, timing, decoder, rescaling, home, test, estimates):
    for estimate in estimates:
        new = day(set_name, test)
        seen = view(timing, estimate, rescaling, home, new)
        yield estimate, scores(timing, decoder, seen, new)["r2"]


def after_last(set_name, timing, last, wanted=None):
    """All decoders fitted on the days up to `last`, scored on every later day.
    `wanted` limits this to a set of (decoder, training, k, dropped, seed)."""
    home = day(set_name, last)
    later = range(last + 1, len(session_set(set_name)))
    rows = []
    for name, training, k, dropped in variants(set_name, timing):
        seeds = SEEDS if name == "recurrent" else [0]
        if wanted:
            seeds = [s for s in seeds if (name, training, k, dropped, s) in wanted]
        if not seeds:
            continue
        used = [day(set_name, i) for i in range(last - k + 1, last + 1)]
        number = len(home.train) // k if training == "same_count" else None
        floor = settings_of(set_name)[timing]["rescale"][name]["floor"]
        recording, trials = join(timing, used, home, floor, number)
        estimates = ["all", "running"] if training == "latest" else ["all"]
        for seed in seeds:
            decoder, rescaling = fit(
                set_name, timing, name, training, k, dropped, seed, recording, trials
            )  # fmt: skip
            for test in later:
                for estimate, value in score_views(
                    set_name, timing, decoder, rescaling, home, test, estimates
                ):
                    rows.append(
                        row(set_name, timing, name, training, k, dropped, estimate, seed,
                            last, test, value)
                    )  # fmt: skip
    return rows


def of_test_day(set_name, timing, test):
    """The decoders that belong to one test day: fitted on days drawn at random
    from all others, and on the labelled trials of the day itself."""
    new = day(set_name, test)
    decoder, _ = fit(
        set_name, timing, "ridge", "new_day", 1, 0.0, 0, new.recording, new.train[:LABELLED]
    )  # fmt: skip
    value = scores(timing, decoder, new.recording, new)["r2"]
    rows = [row(set_name, timing, "ridge", "new_day", 0, 0.0, "nothing", 0, None, test, value)]
    if timing != "cue" or set_name not in SETS:
        return rows
    k = counts_of(set_name)[-1]
    others = [i for i in range(len(session_set(set_name))) if i != test]
    drawn = sorted(random.Random(f"{DRAW_SEED} {set_name} {test}").sample(others, k))
    home = day(set_name, drawn[-1])
    for name in ("ridge", "recurrent"):
        dropped = chosen_settings()["recurrent"]["4"]["drop_electrodes"]
        dropped = dropped if name == "recurrent" else 0.0
        floor = settings_of(set_name)[timing]["rescale"][name]["floor"]
        recording, trials = join(timing, [day(set_name, i) for i in drawn], home, floor)
        for seed in SEEDS if name == "recurrent" else [0]:
            decoder, rescaling = fit(
                set_name, timing, name, "random", k, dropped, seed, recording, trials
            )  # fmt: skip
            for estimate, value in score_views(
                set_name, timing, decoder, rescaling, home, test, ["all"]
            ):
                rows.append(
                    row(set_name, timing, name, "random", k, dropped, estimate, seed,
                        None, test, value)
                )  # fmt: skip
    return rows


def jobs_of(set_name):
    """Last days that have enough days up to them and at least one after them."""
    n, most = len(session_set(set_name)), counts_of(set_name)[-1]
    for timing in TIMINGS if set_name in SETS else ["cue"]:
        for last in range(most - 1, n - 1):
            yield set_name, timing, "after", last
        for test in range(most, n):
            yield set_name, timing, "test", test


def job(set_name, timing, kind, index):
    used = [settings_of(set_name), chosen_settings()]
    label = hashlib.sha256(json.dumps(used).encode()).hexdigest()[:8]
    path = RESULTS / "cache" / f"many_{set_name}_{timing}_{kind}_{index}_{label}.json"
    if path.exists():
        return json.loads(path.read_text())
    compute = after_last if kind == "after" else of_test_day
    rows = compute(set_name, timing, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=RUNS, help=f"any of {RUNS}, default all")
    sets = parser.parse_args().sets
    if not set(sets) <= set(RUNS):
        parser.error(f"choose from {RUNS}")
    jobs = [j for s in sets for j in jobs_of(s)]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        running = {pool.submit(job, *args): args for args in jobs}
        for done, future in enumerate(as_completed(running), 1):
            rows += future.result()
            print(f"{done}/{len(jobs)}", *running[future], flush=True)
    if sets == RUNS:
        rows.sort(key=lambda r: [r[k] for k in KEYS])
        write_csv("part2/many_days.csv", rows)


if __name__ == "__main__":
    main()
