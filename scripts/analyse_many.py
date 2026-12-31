"""Summaries of results/part2/many_days.csv, with intervals by bootstrap over days.

Writes to results/part2/: many_summary.csv (scores), many_differences.csv (paired
differences from the network of the most days) and h7.csv. It first checks that
the network of one day, with no electrode left out, repeats causal.csv.
"""

from collections import defaultdict

import numpy as np
from analyse_part2 import GROUPS as BOUNDS
from analyse_part2 import Group, named
from common import read_csv, write_csv
from many_days import LABELLED, RUNS, chosen_settings, counts_of

from bcidrift.sessions import SETS

GROUPS = ["1-7", "8+"]


def low_high(group, days):
    low, high = BOUNDS[group]
    return low <= days <= high


def load():
    """{(set, timing, decoder, training, k, dropped, estimate): {(last, test): R²}},
    mean over seeds, and {set: {(last, test): days between}}.

    Rows without a last day belong to every pair with their test day.
    """
    collected = defaultdict(lambda: defaultdict(list))
    gaps = defaultdict(dict)
    rows = read_csv("part2/many_days.csv")
    for r in rows:
        key = (r["set"], r["timing"], r["decoder"], r["training"], int(r["k"]),
               float(r["dropped"]), r["estimate"])  # fmt: skip
        collected[key][r["last_date"], r["test_date"]].append(float(r["r2"]))
        if r["last_date"]:
            gaps[r["set"]][r["last_date"], r["test_date"]] = int(r["days"])
    scores = {}
    for key, per_pair in collected.items():
        means = {p: [np.mean(v)] for p, v in per_pair.items()}
        if not next(iter(means))[0]:
            means = {p: means["", p[1]] for p in gaps[key[0]] if ("", p[1]) in means}
        scores[key] = means
    return scores, gaps


def check_one_day(scores):
    """The same network as in causal.py, so the same score on every pair."""
    stored = defaultdict(list)
    for r in read_csv("part2/causal.csv"):
        if r["decoder"] == "recurrent" and r["estimate"] in ("all", "running"):
            key = r["set"], r["timing"], r["estimate"]
            stored[(*key, r["fit_date"], r["test_date"])].append(float(r["r2"]))
    checked, worst = 0, 0.0
    for (set_name, timing, name, training, k, dropped, estimate), per_pair in scores.items():
        if (name, training, k, dropped) != ("recurrent", "latest", 1, 0.0):
            continue
        for pair, (value,) in per_pair.items():
            worst = max(worst, abs(value - np.mean(stored[set_name, timing, estimate, *pair])))
            checked += 1
    print(f"one day against causal.csv: {checked} scores, largest difference {worst:.4f}")
    if not checked or worst > 0.00011:
        raise SystemExit("the network of one day differs from that of causal.py")


def chosen_drop(name, k):
    if name == "ridge" or k == 0:
        return 0.0
    return chosen_settings()["recurrent"]["1" if k == 1 else "4"]["drop_electrodes"]


def summary(scores, groups):
    for (set_name, timing, name, training, k, dropped, estimate), per_pair in scores.items():
        for group in GROUPS:
            if (set_name, group) not in groups:
                continue
            days = groups[set_name, group]
            yield {
                "set": set_name, "timing": timing, "decoder": name, "training": training,
                "k": k, "dropped": dropped, "estimate": estimate, "days": group,
                "pairs": len(days.pairs), **named("r2", days.mean(days.values(per_pair))),
            }  # fmt: skip


def differences(scores, groups):
    """The network of the most days minus each of the others. And the network
    with as many trials as one day, spread over the most days, minus that of one
    day: is it the days or the trials?"""
    for set_name in RUNS:
        most = counts_of(set_name)[-1]
        for timing in ("cue", "stream"):
            for estimate in ("all", "running"):
                key = (set_name, timing, "recurrent", "latest", most,
                       chosen_drop("recurrent", most), estimate)  # fmt: skip
                if key not in scores:
                    continue
                others = {
                    "one day": ("recurrent", "latest", 1, chosen_drop("recurrent", 1), estimate),
                    "ridge, same days": ("ridge", "latest", most, 0.0, estimate),
                    "as many trials as one day": (
                        "recurrent", "same_count", most, chosen_drop("recurrent", 1), estimate
                    ),
                    "days at random": (
                        "recurrent", "random", most, chosen_drop("recurrent", most), estimate
                    ),
                    f"new ridge, {LABELLED} labelled trials": (
                        "ridge", "new_day", 0, 0.0, "nothing"
                    ),
                }  # fmt: skip
                pairs_of = [("most days", key, label, other) for label, other in others.items()]
                spread = (set_name, timing, "recurrent", "same_count", most,
                          chosen_drop("recurrent", 1), estimate)  # fmt: skip
                if spread in scores:
                    one = others["one day"]
                    pairs_of.append(("as many trials, most days", spread, "one day", one))
                for of, first, label, other in pairs_of:
                    other = (set_name, timing, *other) if len(other) == 5 else other
                    if other not in scores:
                        continue
                    for group in GROUPS:
                        if (set_name, group) not in groups:
                            continue
                        days = groups[set_name, group]
                        gap = days.values(scores[first]) - days.values(scores[other])
                        yield {
                            "set": set_name, "timing": timing, "estimate": estimate,
                            "k": most, "of": of, "against": label, "days": group,
                            "pairs": len(days.pairs), **named("difference", days.mean(gap)),
                        }  # fmt: skip


def h7_rows(scores, groups):
    """The numbers H7 is judged by (docs/plan2.md): centre-out, go cue, 8 days or more."""
    for set_name in SETS.keys() & set(RUNS):
        days = groups[set_name, "8+"]

        def values(name, training, k, estimate="all", d=days, s=set_name):
            return d.values(scores[s, "cue", name, training, k, chosen_drop(name, k), estimate])

        most = counts_of(set_name)[-1]
        one, six = (values("recurrent", "latest", k) for k in (1, most))
        new = values("ridge", "new_day", 0, "nothing")
        gain, minus_new = days.mean(six - one), days.mean(six - new)
        yield {
            "set": set_name, "pairs": len(days.pairs), "k": most,
            **named("one_day", days.mean(one)), **named("most_days", days.mean(six)),
            **named("new_ridge", days.mean(new)), **named("gain", gain),
            **named("minus_new", minus_new),
            "beats": gain[1] > 0, "reaches": bool(six.mean() >= new.mean()),
        }  # fmt: skip


def main():
    scores, gaps = load()
    check_one_day(scores)
    # With few days a set may have no pair in a group.
    groups = {
        (s, g): Group(s, g, gaps[s])
        for s in RUNS
        for g in GROUPS
        if any(low_high(g, d) for d in gaps[s].values())
    }
    write_csv("part2/many_summary.csv", list(summary(scores, groups)))
    write_csv("part2/many_differences.csv", list(differences(scores, groups)))
    rows = sorted(h7_rows(scores, groups), key=lambda r: r["set"])
    write_csv("part2/h7.csv", rows)


if __name__ == "__main__":
    main()
