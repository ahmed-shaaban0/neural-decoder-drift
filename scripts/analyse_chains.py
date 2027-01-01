"""Judge H8 from results/part2/chains.csv and draw figures/chains.png.

Writes chains_summary.csv (mean R² by days since the chain started) and
h8.csv (the two differences that decide H8). The unit is the chain: seeds and
days are averaged within it first, and chains are drawn with replacement.
"""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from common import read_csv, write_csv

from bcidrift.sessions import ROOT

GROUPS = {"1-3": (1, 3), "4-7": (4, 7), "8-14": (8, 14), "15+": (15, 10**6)}
MONKEYS = {"main": "monkey C", "second": "monkey M"}
METHODS = {"self": "recalibrates itself", "fixed": "fixed, one day"}


def interval(values, draws=5000):
    values = np.asarray(values)
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return round(float(values.mean()), 4), round(float(low), 4), round(float(high), 4)


def main():
    rows = read_csv("part2/chains.csv")
    seeds = defaultdict(list)
    for r in rows:
        key = r["set"], r["decoder"], r["method"], r["start"], r["test_date"], int(r["days"])
        seeds[key].append(float(r["r2"]))
    score = {k: float(np.mean(v)) for k, v in seeds.items()}

    def chains(set_name, decoder, method, low, high):
        """Mean of every chain over the days in [low, high]."""
        out = defaultdict(list)
        for (s, d, m, start, _, days), value in score.items():
            if (s, d, m) == (set_name, decoder, method) and low <= days <= high:
                out[start].append(value)
        return {k: float(np.mean(v)) for k, v in sorted(out.items())}

    summary, judged = [], []
    for set_name in MONKEYS:
        last_date = max(k[4] for k in score if k[0] == set_name)
        for decoder in ("recurrent", "ridge"):
            for method in ("self", "fixed", "fixed_many"):
                for group, (low, high) in GROUPS.items():
                    values = list(chains(set_name, decoder, method, low, high).values())
                    if values:
                        mean, lower, upper = interval(values)
                        summary.append(
                            {"set": set_name, "decoder": decoder, "method": method, "days": group,
                             "chains": len(values), "r2": mean, "low": lower, "high": upper}
                        )  # fmt: skip
            own = chains(set_name, decoder, "self", 1, 14)
            one = chains(set_name, decoder, "fixed", 1, 14)
            end = {
                m: {k[3]: v for k, v in score.items()
                    if k[:3] == (set_name, decoder, m) and k[4] == last_date}
                for m in ("self", "fixed_many")
            }  # fmt: skip
            for name, differences in [
                ("first_two_weeks", [own[s] - one[s] for s in own]),
                ("last_day", [end["self"][s] - v for s, v in sorted(end["fixed_many"].items())]),
            ]:
                mean, lower, upper = interval(differences)
                judged.append(
                    {"set": set_name, "decoder": decoder, "comparison": name,
                     "chains": len(differences), "difference": mean, "low": lower, "high": upper}
                )  # fmt: skip
    write_csv("part2/chains_summary.csv", summary)
    write_csv("part2/h8.csv", judged)
    for r in summary + judged:
        print(*r.values())
    figure(summary)


def figure(summary):
    rows = {(r["set"], r["decoder"], r["method"], r["days"]): r for r in summary}
    colours = {"recurrent": "#0072b2", "ridge": "#d55e00"}
    names = {"recurrent": "Network", "ridge": "Ridge"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    for axis, (set_name, title) in zip(axes, MONKEYS.items(), strict=True):
        for decoder, colour in colours.items():
            for method, line in (("self", "-"), ("fixed", "--")):
                found = [
                    (i, rows.get((set_name, decoder, method, g))) for i, g in enumerate(GROUPS)
                ]
                x = [i for i, r in found if r]
                y = [r["r2"] for _, r in found if r]
                axis.plot(
                    x, y, line, color=colour, marker="o", lw=2,
                    label=f"{names[decoder]}, {METHODS[method]}",
                )  # fmt: skip
        axis.set_title(title)
        axis.set_xticks(range(len(GROUPS)), GROUPS)
        axis.set_xlabel("days since the labelled day")
        axis.grid(alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mean R²")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "chains.png", dpi=200)


if __name__ == "__main__":
    main()
