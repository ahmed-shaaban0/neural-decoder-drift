"""The drift curve without repair, for the main set and the second animal.

Writes results/drift_pairs.csv (every pair of days), results/drift_summary.csv
(means by days between, with intervals) and results/drift_info.json. The main
set is also run without the correction of the flagged sessions.
"""

import json
from datetime import date

from common import RESULTS, write_csv

from bcidrift.drift import all_pairs, bootstrap_mean
from bcidrift.sessions import session_set
from bcidrift.settings import DECODERS, frozen_settings
from bcidrift.trials import load_day

RUNS = [("main", True), ("main", False), ("second", True)]
GAPS = [(0, 0), (1, 3), (4, 7), (8, 14), (15, 28), (29, 60)]
DRAWS, SEED = 2000, 0


def days_between(first, second):
    return (date.fromisoformat(second.date) - date.fromisoformat(first.date)).days


def pairs_of_run(set_name, rescale):
    sessions = session_set(set_name)
    days = [load_day(s, rescale) for s in sessions]
    for name in DECODERS:
        for i, j, result in all_pairs(name, days):
            yield {
                "set": set_name,
                "rescaled": int(rescale),
                "decoder": name,
                "fit_date": sessions[i].date,
                "test_date": sessions[j].date,
                "days": (
                    date.fromisoformat(sessions[j].date) - date.fromisoformat(sessions[i].date)
                ).days,
                "r2": round(result["r2"], 4),
                "angle_deg": round(result["angle_deg"], 2),
            }


def summarise(pairs, set_name, rescale, name):
    chosen = [
        p
        for p in pairs
        if (p["set"], p["rescaled"], p["decoder"]) == (set_name, int(rescale), name)
    ]
    dates = sorted({p["fit_date"] for p in chosen})
    for low, high in GAPS:
        group = [p for p in chosen if low <= p["days"] <= high]
        row = {
            "set": set_name,
            "rescaled": int(rescale),
            "decoder": name,
            "min_days": low,
            "max_days": high,
            "pairs": len(group),
        }
        for key in ("r2", "angle_deg"):
            mean, lower, upper = bootstrap_mean(
                [p[key] for p in group],
                [dates.index(p["fit_date"]) for p in group],
                [dates.index(p["test_date"]) for p in group],
                len(dates),
                DRAWS,
                SEED,
            )
            row |= {key: round(mean, 4), f"{key}_low": round(lower, 4)}
            row[f"{key}_high"] = round(upper, 4)
        yield row


def main():
    pairs = [p for run in RUNS for p in pairs_of_run(*run)]
    summary = [row for run in RUNS for name in DECODERS for row in summarise(pairs, *run, name)]
    write_csv("drift_pairs.csv", pairs)
    write_csv("drift_summary.csv", summary)
    info = {"settings": frozen_settings(), "bootstrap_draws": DRAWS, "seed": SEED}
    (RESULTS / "drift_info.json").write_text(json.dumps(info, indent=2) + "\n")
    for row in summary:
        print(
            f"{row['set']:7s} rescaled={row['rescaled']} {row['decoder']:7s} "
            f"{row['min_days']:2d}-{row['max_days']:2d} days n={row['pairs']:3d} "
            f"R² {row['r2']:6.2f} [{row['r2_low']:.2f}, {row['r2_high']:.2f}] "
            f"angle {row['angle_deg']:.0f}"
        )


if __name__ == "__main__":
    main()
