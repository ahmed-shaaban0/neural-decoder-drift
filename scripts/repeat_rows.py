"""Compute stored result rows again in a fresh process and compare them.

Rows of results/part2/causal.csv are drawn at random. Exits with an error if any
score differs by more than the rounding.
"""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor

from causal import KEYS, compute
from common import read_csv

from bcidrift.sessions import session_set


def repeat(row):
    dates = [s.date for s in session_set(row["set"])]
    key = (row["timing"], row["decoder"], row["estimate"], int(row["seed"]), row["test_date"])
    (again,) = compute(row["set"], dates.index(row["fit_date"]), {key})
    return again


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = random.Random(args.seed).sample(read_csv("part2/causal.csv"), args.rows)
    worst = 0.0
    # Every row gets a process of its own, so nothing can be left over from another.
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:
        for row, again in zip(rows, pool.map(repeat, rows), strict=True):
            gap = max(abs(float(row[k]) - again[k]) for k in ("r2", "r2_late"))
            worst = max(worst, gap)
            print(f"{gap:.4f}", *(row[k] for k in KEYS), flush=True)
    print(f"largest difference in R² over {len(rows)} rows: {worst:.4f}")
    if worst > 0.00011:
        raise SystemExit("some rows could not be repeated")


if __name__ == "__main__":
    main()
