"""Draw figures/few_trials.png and figures/timing.png from results/part2/."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from common import read_csv

from figures import INK, save, style

SETS = {
    "main": "Monkey C, centre-out",
    "second": "Monkey M, centre-out",
    "rt_c": "Monkey C, random targets",
    "rt_m": "Monkey M, random targets",
    "rt_t": "Monkey T, random targets",
}
DECODERS = {
    "recurrent": ("Recurrent network", "#8a3ffc", "P"),
    "ridge": ("Ridge regression", "#257de0", "o"),
    "kalman": ("Kalman filter", "#f47230", "s"),
}
STEPS = ["nothing", "1", "2", "5", "10", "20", "50", "all", "running"]
TICKS = ["0", "1", "2", "5", "10", "20", "50", "all", "run-\nning"]


def rows_of(name, *keys):
    return {tuple(r[k] for k in keys): r for r in read_csv(f"part2/{name}")}


def error(rows, key):
    middle = [float(r[key]) for r in rows]
    low = [m - float(r[f"{key}_low"]) for m, r in zip(middle, rows, strict=True)]
    high = [float(r[f"{key}_high"]) - m for m, r in zip(middle, rows, strict=True)]
    return middle, [low, high]


def few_trials_figure():
    """Scores on the stream, eight days or more, by the trials used for rescaling."""
    rows = rows_of("summary.csv", "set", "timing", "decoder", "estimate", "days")
    figure, axes = plt.subplots(1, 5, figsize=(13.5, 4.0), sharey=True)
    for axis, (set_name, title) in zip(axes, SETS.items(), strict=True):
        for k, (name, (label, colour, marker)) in enumerate(DECODERS.items()):
            chosen = [rows[set_name, "stream", name, step, "8+"] for step in STEPS]
            middle, bars = error(chosen, "r2")
            x = [i + 0.12 * (k - 1) for i in range(len(STEPS))]
            x[-1] += 0.5
            kwargs = {"color": colour, "marker": marker, "ms": 5, "elinewidth": 0.9, "capsize": 2}
            axis.errorbar(
                x[:-1], middle[:-1], [b[:-1] for b in bars], lw=1.8, label=label, **kwargs
            )
            axis.errorbar(x[-1:], middle[-1:], [b[-1:] for b in bars], lw=0, **kwargs)
        style(axis, title)
        axis.set_xticks([*range(len(STEPS) - 1), len(STEPS) - 0.5], TICKS)
    axes[0].set_ylabel("R² of cursor velocity", color=INK)
    axes[0].set_ylim(-1, 1)
    figure.supxlabel(
        "Unlabelled trials of the new day used for rescaling", color=INK, fontsize=10, y=0.03
    )
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", ncols=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.02, 1, 0.93))
    save(figure, "few_trials.png")


def timing_figure():
    """The same decoders with the go cue and on the stream."""
    rows = rows_of("summary.csv", "set", "timing", "decoder", "estimate", "days")
    figure, axes = plt.subplots(2, 5, figsize=(13.5, 6.0), sharey=True, sharex=True)
    parts = (("0", "nothing", "same day"), ("8+", "all", "8 days or more, rescaled"))
    for line, (days, estimate, when) in zip(axes, parts, strict=True):
        for axis, (set_name, title) in zip(line, SETS.items(), strict=True):
            for name, (label, colour, marker) in DECODERS.items():
                chosen = [rows[set_name, t, name, estimate, days] for t in ("cue", "stream")]
                middle, bars = error(chosen, "r2")
                shift = {"recurrent": 0, "ridge": -0.03, "kalman": 0.03}[name]
                axis.errorbar(
                    [shift, 1 + shift], middle, bars, color=colour, marker=marker, ms=6, lw=2,
                    elinewidth=1, capsize=3, label=label,
                )  # fmt: skip
            crossed = [rows[set_name, "stream", "recurrent_cue", estimate, days]]
            middle, bars = error(crossed, "r2")
            axis.errorbar(
                [1.14], middle, bars, color="#8a3ffc", marker="P", mfc="white", ms=6, lw=0,
                elinewidth=1, capsize=3, label="Recurrent network trained from the go cue",
            )  # fmt: skip
            style(axis, f"{title}\n{when}")
            axis.set_xticks([0, 1], ["from the\ngo cue", "stream,\nno cue"])
            axis.set_xlim(-0.3, 1.35)
        line[0].set_ylabel("R² of cursor velocity", color=INK)
    axes[0, 0].set_ylim(0, 1)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", ncols=4, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save(figure, "timing.png")


if __name__ == "__main__":
    few_trials_figure()
    timing_figure()
