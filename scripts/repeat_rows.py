"""Compute stored result rows again in a fresh process and compare them.

Rows of results/part2/causal.csv, or of many_days.csv, are drawn at random.
Exits with an error if any score differs by more than the rounding.
"""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor

import many_days
from causal import KEYS, compute
from common import read_csv

from bcidrift.sessions import session_set


def repeat(row):
    dates = [s.date for s in session_set(row["set"])]
    key = (row["timing"], row["decoder"], row["estimate"], int(row["seed"]), row["test_date"])
    (again,) = compute(row["set"], dates.index(row["fit_date"]), {key})
    return again


def repeat_many(row):
    set_name, timing = row["set"], row["timing"]
    dates = [s.date for s in session_set(set_name)]
    if row["last_date"]:
        key = (row["decoder"], row["training"], int(row["k"]), float(row["dropped"]),
               int(row["seed"]))  # fmt: skip
        rows = many_days.after_last(set_name, timing, dates.index(row["last_date"]), {key})
    else:
        rows = many_days.of_test_day(set_name, timing, dates.index(row["test_date"]))
    (again,) = [r for r in rows if all(str(r[k]) == row[k] for k in many_days.KEYS)]
    return again


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", choices=["causal", "many_days"], default="causal")
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    many = args.table == "many_days"
    keys = many_days.KEYS if many else KEYS
    values = ["r2"] if many else ["r2", "r2_late"]
    rows = random.Random(args.seed).sample(read_csv(f"part2/{args.table}.csv"), args.rows)
    worst = 0.0
    # Every row gets a process of its own, so nothing can be left over from another.
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:
        for row, again in zip(rows, pool.map(repeat_many if many else repeat, rows), strict=True):
            gap = max(abs(float(row[k]) - again[k]) for k in values)
            worst = max(worst, gap)
            print(f"{gap:.4f}", *(row[k] for k in keys), flush=True)
    print(f"largest difference in R² over {len(rows)} rows: {worst:.4f}")
    if worst > 0.00011:
        raise SystemExit("some rows could not be repeated")


if __name__ == "__main__":
    main()
