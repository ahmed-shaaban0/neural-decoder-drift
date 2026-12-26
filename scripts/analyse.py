"""Summaries of results/pairs.csv, with intervals by bootstrap over days.

Writes results/summary.csv (scores by days between), results/worth.csv (labelled
trials a method is worth), results/differences.csv (paired comparisons, for the
hypotheses) and results/drift_relation.csv (what changes with the electrodes,
and how that relates to the loss of the decoder).
"""

from collections import defaultdict
from datetime import date

import numpy as np
from common import read_csv, write_csv

from bcidrift.drift import bootstrap_weights, trials_worth
from bcidrift.sessions import session_set
from bcidrift.settings import LABELLED

GROUPS = {
    "1-7": (1, 7),
    "8-14": (8, 14),
    "15-28": (15, 28),
    "29+": (29, 60),
    "1+": (1, 60),
    "8+": (8, 60),
}
DRAWS, SEED = 2000, 0


def load_scores():
    """{(set, rescaled, control, decoder, method, labelled): {(fit, test): values}}
    with values = [R², angle, labelled trials used], averaged over seeds."""
    collected = defaultdict(lambda: defaultdict(list))
    for r in read_csv("pairs.csv"):
        key = (r["set"], int(r["rescaled"]), r["control"], r["decoder"], r["method"],
               int(r["labelled"]))  # fmt: skip
        collected[key][r["fit_date"], r["test_date"]].append(
            [float(r["r2"]), float(r["angle_deg"]), float(r["used"])]
        )
    return {
        key: {pair: np.mean(v, axis=0) for pair, v in pairs.items()}
        for key, pairs in collected.items()
    }


class Days:
    """The pairs of days of one group, and the bootstrap over their days."""

    def __init__(self, set_name, group):
        dates = [s.date for s in session_set(set_name)]
        low, high = GROUPS[group]
        self.pairs, first, second = [], [], []
        for i, a in enumerate(dates):
            for j in range(i + 1, len(dates)):
                between = (date.fromisoformat(dates[j]) - date.fromisoformat(a)).days
                if low <= between <= high:
                    self.pairs.append((a, dates[j]))
                    first.append(i)
                    second.append(j)
        self.weights = bootstrap_weights(first, second, len(dates), DRAWS, SEED)

    def values(self, scores, column=0):
        new = next(iter(scores))[0] == ""  # a new decoder does not depend on the old day
        return np.array([scores["" if new else a, b][column] for a, b in self.pairs])

    def interval(self, values):
        """Mean and 95 % interval. Pairs without a value (NaN) are left out."""
        known = np.isfinite(values)
        weights = self.weights[:, known]
        total = weights.sum(axis=1)
        means = weights[total > 0] @ values[known] / total[total > 0]
        low, high = np.percentile(means, [2.5, 97.5])
        return round(float(values[known].mean()), 4), round(float(low), 4), round(float(high), 4)


def summary(scores, groups):
    for key, per_pair in scores.items():
        set_name, rescaled, control, name, method, labelled = key
        if control == "halves":
            continue
        for group in GROUPS:
            days = groups[set_name, group]
            r2 = days.interval(days.values(per_pair, 0))
            angle = days.interval(days.values(per_pair, 1))
            yield {
                "set": set_name, "rescaled": rescaled, "control": control, "decoder": name,
                "method": method, "labelled": labelled, "days": group, "pairs": len(days.pairs),
                "r2": r2[0], "r2_low": r2[1], "r2_high": r2[2],
                "angle_deg": angle[0], "angle_low": angle[1], "angle_high": angle[2],
            }  # fmt: skip


def shown(number, most):
    """Worth in trials as text: below the curve, above it, or a whole number."""
    if number == 0:
        return f"<{LABELLED[0]}"
    if number == float("inf"):
        return f">{most:.0f}"
    return f"{number:.0f}"


def worth(scores, groups):
    for key, per_pair in scores.items():
        set_name, rescaled, control, name, method, labelled = key
        if control != "none" or method == "new" or name == "recurrent":
            continue
        for group in GROUPS:
            days = groups[set_name, group]
            values = days.values(per_pair)
            curves = [scores[set_name, rescaled, "none", name, "new", n] for n in LABELLED]
            curve = np.array([days.values(c) for c in curves])  # (trials, pairs)
            used = [days.values(c, 2).mean() for c in curves]
            point = trials_worth(values.mean(), curve.mean(axis=1), used)
            draws = [
                trials_worth(v, c, used)
                for v, c in zip(days.weights @ values, days.weights @ curve.T, strict=True)
            ]
            low = np.percentile(draws, 2.5, method="lower")
            high = np.percentile(draws, 97.5, method="higher")
            yield {
                "set": set_name, "rescaled": rescaled, "decoder": name, "method": method,
                "labelled": labelled, "days": group, "r2": round(float(values.mean()), 4),
                "worth": shown(point, used[-1]), "worth_low": shown(low, used[-1]),
                "worth_high": shown(high, used[-1]),
            }  # fmt: skip


def differences(scores, groups):
    def row(set_name, name, comparison, group, values, days):
        mean, low, high = days.interval(values)
        return {
            "set": set_name, "decoder": name, "comparison": comparison, "days": group,
            "pairs": len(days.pairs), "difference": mean, "low": low, "high": high,
        }  # fmt: skip

    for set_name in ("main", "second"):

        def get(name, method, labelled=0, control="none", s=set_name):
            return scores[s, 1, control, name, method, labelled]

        for name in ("ridge", "kalman"):
            compared = [
                (f"{a} - {b}", get(name, a), get(name, b))
                for a, b in [
                    ("rescale", "nothing"),
                    ("coral", "rescale"),
                    ("factors", "rescale"),
                    ("self_training", "rescale"),
                    ("drop", "rescale"),
                ]  # fmt: skip
            ]
            compared += [
                (f"prior - new, {n} trials", get(name, "prior", n), get(name, "new", n))
                for n in LABELLED
            ]
            compared += [
                (f"shuffled {m} - shuffled nothing", get(name, m, control="shuffled"),
                 get(name, "nothing", control="shuffled"))
                for m in ("rescale", "coral", "factors", "drop")
            ]  # fmt: skip
            for comparison, first, second in compared:
                for group in GROUPS:
                    days = groups[set_name, group]
                    values = days.values(first) - days.values(second)
                    yield row(set_name, name, comparison, group, values, days)

            # Does the advantage over rescaling grow with the days between?
            for method in ("coral", "factors"):
                parts = []
                for group in ("1-7", "29+"):
                    days = groups[set_name, group]
                    gain = days.values(get(name, method)) - days.values(get(name, "rescale"))
                    parts.append((gain.mean(), days.weights @ gain))
                draws = min(len(p[1]) for p in parts)
                change = parts[1][1][:draws] - parts[0][1][:draws]
                low, high = np.percentile(change, [2.5, 97.5])
                yield {
                    "set": set_name, "decoder": name,
                    "comparison": f"growth of {method} - rescale", "days": "29+ minus 1-7",
                    "pairs": "", "difference": round(float(parts[1][0] - parts[0][0]), 4),
                    "low": round(float(low), 4), "high": round(float(high), 4),
                }  # fmt: skip

            # The same day in two halves: alignment must do no harm.
            base = get(name, "nothing", control="halves")
            for method in ("rescale", "coral", "factors", "drop", "self_training"):
                other = get(name, method, control="halves")
                dates = sorted(base)
                values = np.array([other[d][0] - base[d][0] for d in dates])
                index = np.arange(len(dates))
                weights = bootstrap_weights(index, index, len(dates), DRAWS, SEED)
                low, high = np.percentile(weights @ values, [2.5, 97.5])
                yield {
                    "set": set_name, "decoder": name, "comparison": f"halves {method} - nothing",
                    "days": "0", "pairs": len(dates),
                    "difference": round(float(values.mean()), 4),
                    "low": round(float(low), 4), "high": round(float(high), 4),
                }  # fmt: skip

        for method in ("nothing", "rescale", "coral"):
            for group in GROUPS:
                days = groups[set_name, group]
                values = days.values(get("recurrent", method)) - days.values(get("ridge", method))
                label = f"recurrent - ridge, {method}"
                yield row(set_name, "recurrent", label, group, values, days)


def ranks(values):
    order = np.argsort(np.argsort(values)).astype(float)
    for value in np.unique(values):  # ties get their mean rank
        order[values == value] = order[values == value].mean()
    return order


def drift_relation(scores, groups):
    """Each measure by days between, and its rank correlation with the loss."""
    measures = {(r["set"], r["fit_date"], r["test_date"]): r for r in read_csv("what_drifts.csv")}
    names = [
        "silent_on_one_day",
        "direction_change_deg",
        "rate_change_log2",
        "profile_change",
    ]
    for set_name in ("main", "second"):
        dates = [s.date for s in session_set(set_name)]
        ridge = scores[set_name, 1, "none", "ridge", "nothing", 0]
        everything = groups[set_name, "1+"]
        loss = np.array([ridge[b, b][0] - ridge[a, b][0] for a, b in everything.pairs])
        for name in [*names, "named minus other direction change"]:
            row = {"set": set_name, "measure": name}
            if name in names:
                row["same_day"] = round(
                    float(np.mean([float(measures[set_name, d, d][name]) for d in dates])), 4
                )
            for group in GROUPS:
                days = groups[set_name, group]
                if name in names:
                    values = [float(measures[set_name, a, b][name]) for a, b in days.pairs]
                else:
                    values = [
                        float(measures[set_name, a, b]["named_direction_change_deg"] or "nan")
                        - float(measures[set_name, a, b]["other_direction_change_deg"] or "nan")
                        for a, b in days.pairs
                    ]
                row[group], row[f"{group}_low"], row[f"{group}_high"] = days.interval(
                    np.array(values)
                )
            row["rank_correlation_with_loss"] = ""
            if name in names:
                values = np.array([float(measures[set_name, a, b][name])
                                   for a, b in everything.pairs])  # fmt: skip
                row["rank_correlation_with_loss"] = round(
                    float(np.corrcoef(ranks(values), ranks(loss))[0, 1]), 3
                )
            row.setdefault("same_day", "")
            yield row


def main():
    scores = load_scores()
    groups = {(s, g): Days(s, g) for s in ("main", "second") for g in GROUPS}
    write_csv("summary.csv", list(summary(scores, groups)))
    write_csv("worth.csv", list(worth(scores, groups)))
    write_csv("differences.csv", list(differences(scores, groups)))
    rows = list(drift_relation(scores, groups))
    keys = ["set", "measure", "same_day"]
    keys += [k for g in GROUPS for k in (g, f"{g}_low", f"{g}_high")]
    keys += ["rank_correlation_with_loss"]
    write_csv("drift_relation.csv", [{k: r[k] for k in keys} for r in rows])


if __name__ == "__main__":
    main()
