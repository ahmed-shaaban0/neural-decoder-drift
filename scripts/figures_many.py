"""Draw figures/many_days.png from results/part2/.

Monkeys M and T with random targets have six days, which leaves one pair and no
pair of days 8 or more apart after four days of training. They are not drawn.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from analyse_many import chosen_drop
from common import read_csv
from figures_part2 import DECODERS, SETS, error
from many_days import LABELLED, counts_of

from figures import INK, save, style

DRAWN = ["main", "second", "rt_c"]
CONTROLS = {
    "same_count": ("Network, as many trials as one day", "D"),
    "random": ("Network, days drawn at random", "X"),
}


def many_days_figure():
    """Scores eight days or more after the last training day, by training days."""
    rows = {
        (r["set"], r["decoder"], r["training"], int(r["k"]), float(r["dropped"])): r
        for r in read_csv("part2/many_summary.csv")
        if r["timing"] == "cue" and r["days"] == "8+" and r["estimate"] != "running"
    }
    figure, axes = plt.subplots(1, 3, figsize=(10.0, 4.4), sharey=True)
    for axis, set_name in zip(axes, DRAWN, strict=True):
        title = SETS[set_name]
        counts = counts_of(set_name)
        x = range(len(counts))
        for name in ("recurrent", "ridge"):
            label, colour, marker = DECODERS[name]
            chosen = [rows[set_name, name, "latest", k, chosen_drop(name, k)] for k in counts]
            middle, bars = error(chosen, "r2")
            axis.errorbar(
                x, middle, bars, color=colour, marker=marker, ms=6, lw=2, elinewidth=1,
                capsize=3, label=label,
            )  # fmt: skip
        colour = DECODERS["recurrent"][1]
        for place, (training, (label, marker)) in enumerate(CONTROLS.items()):
            k = counts[-1]
            trained_like = 1 if training == "same_count" else k
            key = set_name, "recurrent", training, k, chosen_drop("recurrent", trained_like)
            if key in rows:
                middle, bars = error([rows[key]], "r2")
                axis.errorbar(
                    [len(counts) - 0.75 + 0.25 * place], middle, bars, color=colour,
                    marker=marker, mfc="white", ms=7, lw=0, elinewidth=1, capsize=3, label=label,
                )  # fmt: skip
        new = rows[set_name, "ridge", "new_day", 0, 0.0]
        axis.axhline(
            float(new["r2"]), color=INK, lw=1.2, ls="--",
            label=f"New ridge decoder, up to {LABELLED} labelled trials of the test day",
        )  # fmt: skip
        style(axis, title)
        axis.set_xticks(x, counts)
        axis.set_xlim(-0.3, len(counts) - 0.2)
    axes[0].set_ylabel("R² of cursor velocity, 8 days or more", color=INK)
    axes[0].set_ylim(0, 1)
    figure.supxlabel("Days of training", color=INK, fontsize=10, y=0.03)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", ncols=2, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.02, 1, 0.82))
    save(figure, "many_days.png")


if __name__ == "__main__":
    many_days_figure()
