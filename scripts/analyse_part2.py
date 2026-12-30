"""Summaries of results/part2/causal.csv, with intervals by bootstrap over days.

Writes to results/part2/: summary.csv (scores), few_trials.csv (H5: what share of
the gain of rescaling is there with few trials) and timing.csv (H6: what share of
the lead of the network over the other decoders is left on the stream) and
parts_summary.csv (which part of the timing the loss comes from).
"""

from collections import defaultdict

import numpy as np
from causal import ESTIMATES, RUNS
from common import read_csv, write_csv

from bcidrift.drift import bootstrap_weights
from bcidrift.sessions import session_set

GROUPS = {"0": (0, 0), "1-7": (1, 7), "8+": (8, 999)}
DRAWS, SEED = 2000, 0


def load():
    """{(set, timing, decoder, estimate): {(fit, test): [R², late R²]}}, mean over
    seeds, and {set: {(fit, test): days between}}."""
    collected, gaps = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for r in read_csv("part2/causal.csv"):
        pair = r["fit_date"], r["test_date"]
        key = r["set"], r["timing"], r["decoder"], r["estimate"]
        collected[key][pair].append([float(r["r2"]), float(r["r2_late"])])
        gaps[r["set"]][pair] = int(r["days"])
    means = {k: {p: np.mean(v, axis=0) for p, v in d.items()} for k, d in collected.items()}
    return means, gaps


class Group:
    """The pairs of days of one set with a number of days between, and the
    bootstrap over their days."""

    def __init__(self, set_name, name, gaps):
        low, high = GROUPS[name]
        dates = [s.date for s in session_set(set_name)]
        self.pairs = sorted(p for p, days in gaps.items() if low <= days <= high)
        first, second = ([dates.index(p[k]) for p in self.pairs] for k in (0, 1))
        self.weights = bootstrap_weights(first, second, len(dates), DRAWS, SEED)

    def values(self, scores, column=0):
        return np.array([scores[p][column] for p in self.pairs])

    def mean(self, values):
        low, high = np.percentile(self.weights @ values, [2.5, 97.5])
        return [round(float(v), 4) for v in (values.mean(), low, high)]

    def ratio(self, above, below):
        """Ratio of two means. Draws are paired."""
        low, high = np.percentile(
            (self.weights @ above) / (self.weights @ below), [2.5, 97.5]
        )  # fmt: skip
        return [round(float(v), 4) for v in (above.mean() / below.mean(), low, high)]


def named(name, values):
    return dict(zip((name, f"{name}_low", f"{name}_high"), values, strict=True))


def summary(scores, groups):
    for (set_name, timing, decoder, estimate), per_pair in scores.items():
        for group in GROUPS:
            if group == "0" and estimate not in ("nothing", "running"):
                continue
            days = groups[set_name, group]
            yield {
                "set": set_name, "timing": timing, "decoder": decoder, "estimate": estimate,
                "days": group, "pairs": len(days.pairs),
                **named("r2", days.mean(days.values(per_pair))),
                **named("late", days.mean(days.values(per_pair, 1))),
            }  # fmt: skip


def few_trials(scores, groups):
    """Gain over no repair, as a share of the gain with all training trials."""
    for set_name, timing, decoder, estimate in scores:
        if estimate in ("nothing", "all"):
            continue
        for group in ("1-7", "8+"):
            days = groups[set_name, group]

            def values(name, column=0, d=days, k=(set_name, timing, decoder)):
                return d.values(scores[*k, name], column)

            full = values("all") - values("nothing")
            gain = values(estimate) - values("nothing")
            yield {
                "set": set_name, "timing": timing, "decoder": decoder, "estimate": estimate,
                "days": group, "pairs": len(days.pairs),
                **named("gain", days.mean(gain)),
                **named("share", days.ratio(gain, full)),
                **named("minus_all", days.mean(values(estimate) - values("all"))),
                **named("late_minus_20", days.mean(values(estimate, 1) - values("20", 1))),
            }  # fmt: skip


def timing_rows(scores, groups):
    """Lead of the network with the go cue and on the stream."""
    for set_name in RUNS:
        for other in ("ridge", "kalman"):
            for group, estimate in (("0", "nothing"), ("1-7", "all"), ("8+", "all"),
                                    ("8+", "running")):  # fmt: skip
                days = groups[set_name, group]

                def lead(timing, network="recurrent", d=days, s=set_name, o=other, e=estimate):
                    return d.values(scores[s, timing, network, e]) - d.values(
                        scores[s, timing, o, e]
                    )

                cue, stream = lead("cue"), lead("stream")
                yield {
                    "set": set_name, "against": other, "days": group, "estimate": estimate,
                    "pairs": len(days.pairs),
                    **named("lead_cue", days.mean(cue)),
                    **named("lead_stream", days.mean(stream)),
                    **named("share", days.ratio(stream, cue)),
                    **named("share_trained_with_cue",
                            days.ratio(lead("stream", "recurrent_cue"), cue)),
                }  # fmt: skip


def parts_rows(scores, groups):
    """The combinations of timing_parts.py, 8 days or more, and the share of the lead
    over ridge regression that each keeps. Ridge gets the same rescaling."""
    parts = defaultdict(dict)
    for r in read_csv("part2/timing_parts.csv"):
        key = r["set"], r["trained"], r["run"], r["rescaled"]
        parts[key][r["fit_date"], r["test_date"]] = [float(r["r2"])]
    for (set_name, trained, run, looked_at), per_pair in parts.items():
        days = groups[set_name, "8+"]

        def ridge(timing, d=days, s=set_name):
            return d.values(scores[s, timing, "ridge", "all"])

        network = days.values(per_pair)
        full = days.values(parts[set_name, "cue", "cue", "cue"]) - ridge("cue")
        yield {
            "set": set_name, "trained": trained, "run": run, "rescaled": looked_at,
            "pairs": len(days.pairs), **named("r2", days.mean(network)),
            **named("share", days.ratio(network - ridge(looked_at), full)),
        }  # fmt: skip


def main():
    scores, gaps = load()
    groups = {(s, g): Group(s, g, gaps[s]) for s in RUNS for g in GROUPS}
    order = {e: i for i, e in enumerate(ESTIMATES)}
    scores = dict(sorted(scores.items(), key=lambda kv: (*kv[0][:3], order[kv[0][3]])))
    write_csv("part2/summary.csv", list(summary(scores, groups)))
    write_csv("part2/few_trials.csv", list(few_trials(scores, groups)))
    write_csv("part2/timing.csv", list(timing_rows(scores, groups)))
    write_csv("part2/parts_summary.csv", list(parts_rows(scores, groups)))


if __name__ == "__main__":
    main()
