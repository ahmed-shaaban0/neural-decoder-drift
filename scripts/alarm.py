"""How well the score of a day can be predicted without labels, and what an
alarm built on that saves.

For every pair of days of a set the features of bcidrift.alarm and the score of
the network are stored (results/part2/alarm_pairs.csv). The predictor is fitted
on the development days only. Monkeys C and M are predicted with it, and the
rules are followed from every first day (alarm_summary.csv, alarm_rules.csv).
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
from chains import day, fitter
from common import RESULTS, write_csv

from bcidrift.alarm import FEATURES, Home, fit_predictor, follow
from bcidrift.chain import reference, rescaled, scores
from bcidrift.drift import bootstrap_weights
from bcidrift.sessions import session_set

SETS_ = ["dev", "main", "second"]
EVERY = [1, 2, 4, 7, 14, 28, 1000]  # calendar days between calibrations


def pairs_of(job):
    set_name, i = job
    home_day = day(set_name, i)
    networks = []
    for seed in (0, 1):
        fit, floor = fitter(set_name, "recurrent", 1, seed)
        networks.append(fit(home_day.recording, home_day.train))
    ridge_fit, ridge_floor = fitter(set_name, "ridge", 1, 0)
    ridge = ridge_fit(home_day.recording, home_day.train)
    home = Home(home_day, networks[0], ridge, networks[1], floor)
    dates = [date.fromisoformat(s.date) for s in session_set(set_name)]
    rows = []
    for j in range(i, len(dates)):
        new = day(set_name, j)
        view = new.recording
        if j > i:
            target = reference("cue", home_day)
            view = rescaled("cue", new, target, "all", {"floor": floor})
        row = {
            "set": set_name, "home": i, "day": j, "days": (dates[j] - dates[i]).days,
            "r2": round(scores("cue", networks[0], view, new)["r2"], 4),
        }  # fmt: skip
        values = home.features(new) if j > i else np.zeros(len(FEATURES))
        rows.append(row | {k: round(float(v), 5) for k, v in zip(FEATURES, values, strict=True)})
    return rows


def ranks(x):
    return np.argsort(np.argsort(x))


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def table(rows, set_name, predict):
    """Predicted score, true score and gap in days for every (home, day)."""
    n = len(session_set(set_name))
    predicted, true, gap = (np.full((n, n), np.nan) for _ in range(3))
    for r in rows:
        if r["set"] == set_name:
            i, j = r["home"], r["day"]
            true[i, j], gap[i, j] = r["r2"], r["days"]
            if j > i:
                predicted[i, j] = predict([r[k] for k in FEATURES])
    return predicted, true, gap


def rule_scores(tables, rule, limit):
    """Share saved and R² lost of one rule, from every first day."""
    predicted, true, gap = tables
    source = predicted if rule == "alarm" else gap
    ask = (
        (lambda h, d: source[h, d] < limit) if rule == "alarm"
        else (lambda h, d: source[h, d] >= limit)
    )  # fmt: skip
    n = len(true)
    return np.array([follow(s, n, ask, true, np.diag(true)) for s in range(n - 1)])


def main():
    jobs = [(s, i) for s in SETS_ for i in range(len(session_set(s)))]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(pairs_of, jobs) for r in part]
    write_csv("part2/alarm_pairs.csv", rows)

    development = [r for r in rows if r["set"] == "dev" and r["day"] > r["home"]]
    predict = fit_predictor(
        [[r[k] for k in FEATURES] for r in development], [r["r2"] for r in development]
    )
    tables = {s: table(rows, s, predict) for s in SETS_}

    # The threshold that saves most on the development days with a loss of 0.05.
    limits = [float(x) for x in np.round(np.arange(0.0, 1.001, 0.01), 2)]
    tried = [(rule_scores(tables["dev"], "alarm", x).mean(axis=0), x) for x in limits]
    allowed = [(saved, x) for (saved, lost), x in tried if lost <= 0.05]
    threshold = max(allowed)[1] if allowed else 1.0

    rules = [("alarm", threshold)] + [("every", n) for n in EVERY]
    rule_rows, summary = [], []
    for set_name in SETS_:
        for rule, limit in rules:
            saved, lost = rule_scores(tables[set_name], rule, limit).mean(axis=0)
            rule_rows.append(
                {"set": set_name, "rule": rule, "limit": limit,
                 "saved": round(float(saved), 4), "lost": round(float(lost), 4)}
            )  # fmt: skip
        predicted, true, gap = tables[set_name]
        i, j = np.triu_indices(len(true), 1)
        # Days are drawn with replacement; a pair counts as often as its days.
        weights = bootstrap_weights(i, j, len(true))
        rng = np.random.default_rng(0)
        for name, values in [("predictor", predicted[i, j]), ("days_since", -gap[i, j])] + [
            (k, np.array([r[k] for r in rows if r["set"] == set_name and r["day"] > r["home"]]))
            for k in FEATURES
        ]:
            draws = []
            for w in weights:
                chosen = rng.choice(len(i), len(i), p=w / w.sum())
                draws.append(spearman(values[chosen], true[i, j][chosen]))
            low, high = np.percentile(draws, [2.5, 97.5])
            summary.append(
                {"set": set_name, "predictor": name, "pairs": len(i),
                 "spearman": round(spearman(values, true[i, j]), 3),
                 "low": round(float(low), 3), "high": round(float(high), 3)}
            )  # fmt: skip
    write_csv("part2/alarm_rules.csv", rule_rows)
    write_csv("part2/alarm_summary.csv", summary)
    for r in summary + rule_rows:
        print(*r.values())
    print("files in", RESULTS / "part2")


if __name__ == "__main__":
    main()
