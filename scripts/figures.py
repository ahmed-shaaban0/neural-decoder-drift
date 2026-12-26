"""Draw figures/drift.png from results/drift_summary.csv, figures/repairs.png from
results/summary.csv and figures/what_drifts.png from results/drift_relation.csv."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from common import read_csv

from bcidrift.sessions import ROOT

# Colour, marker, sideways offset so that the intervals do not hide each other.
STYLE = {
    "ridge": ("Ridge regression", "#257de0", "o", -0.07),
    "kalman": ("Kalman filter", "#f47230", "s", 0.07),
}
PANELS = {"main": "Monkey C (14 days)", "second": "Monkey M (11 days)"}
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e4e4e4"


def label(row):
    low, high = int(row["min_days"]), int(row["max_days"])
    if low == high == 0:
        gap = "same\nday"
    else:
        gap = f"{low} or\nmore" if high >= 60 else f"{low} to\n{high}"
    return f"{gap}\nn={row['pairs']}"


def draw(axis, rows, set_name):
    for name, (title, colour, marker, offset) in STYLE.items():
        for rescaled in (1, 0):
            chosen = [
                r
                for r in rows
                if (r["set"], r["decoder"], int(r["rescaled"])) == (set_name, name, rescaled)
            ]
            if not chosen:
                continue
            x = [i + offset for i in range(len(chosen))]
            mean = [float(r["r2"]) for r in chosen]
            if rescaled:
                error = [
                    [m - float(r["r2_low"]) for m, r in zip(mean, chosen, strict=True)],
                    [float(r["r2_high"]) - m for m, r in zip(mean, chosen, strict=True)],
                ]
                axis.errorbar(
                    x, mean, error, color=colour, marker=marker, ms=6, lw=2,
                    elinewidth=1, capsize=3, label=title,
                )  # fmt: skip
                axis.set_xticks(range(len(chosen)), [label(r) for r in chosen])
            else:
                axis.plot(x, mean, color=colour, lw=1.2, ls=(0, (4, 3)), marker=marker,
                          ms=4, mfc="white", label=f"{title}, scale not corrected")  # fmt: skip
    axis.axhline(0, color=MUTED, lw=1)
    axis.set_title(PANELS[set_name], color=INK, fontsize=11, loc="left")
    axis.set_xlabel("Days between fitting and testing (n: pairs of days)", color=INK)
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)


def drift_figure():
    rows = read_csv("drift_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    for axis, set_name in zip(axes, PANELS, strict=True):
        draw(axis, rows, set_name)
    axes[0].set_ylabel("R² of cursor velocity", color=INK)
    axes[0].set_ylim(-1.2, 1.0)
    handles, names = axes[0].get_legend_handles_labels()
    order = sorted(range(len(names)), key=lambda i: "corrected" in names[i])
    handles, names = [handles[i] for i in order], [names[i] for i in order]
    figure.legend(handles, names, loc="upper center", ncols=4, frameon=False, fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    save(figure, "drift.png")


def save(figure, name):
    out = ROOT / "figures" / name
    out.parent.mkdir(exist_ok=True)
    figure.savefig(out, dpi=200, facecolor="white", metadata={"Software": None})
    plt.close(figure)
    print(f"wrote {out.name}")


# Method: title, colour, marker, line style.
REPAIRS = {
    "nothing": ("No repair", "#8a8a8a", "o", "-"),
    "rescale": ("Rescaling per electrode", "#257de0", "s", "-"),
    "factors": ("Factor alignment", "#b8428c", "D", (0, (5, 3))),
    "prior": ("Old decoder as prior + labelled trials", "#f47230", "^", "-"),
    "new": ("New decoder from labelled trials", "#00957a", "v", (0, (4, 2))),
}
DAY_GROUPS = ["1-7", "8-14", "15-28", "29+"]
SHOWN_TRIALS = 20  # labelled trials of the two recalibration lines in the left panels


def style(axis, title):
    axis.axhline(0, color=MUTED, lw=1)
    axis.set_title(title, color=INK, fontsize=10.5, loc="left")
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8.5, length=0, which="both")
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)


NETWORK = ("Recurrent network, rescaled", "#8a3ffc", "P", "-")


def repairs_figure():
    """By days between, and by labelled trials after the first week. All lines but
    the network are ridge regression."""
    rows = {
        (r["set"], r["method"], int(r["labelled"]), r["days"]): r
        for r in read_csv("summary.csv")
        if (r["rescaled"], r["control"], r["decoder"]) == ("1", "none", "ridge")
    }
    network = {
        (r["set"], r["days"]): r
        for r in read_csv("summary.csv")
        if (r["rescaled"], r["control"], r["decoder"], r["method"])
        == ("1", "none", "recurrent", "rescale")
    }
    worth = [
        r
        for r in read_csv("worth.csv")
        if (r["set"], r["rescaled"], r["decoder"], r["days"]) == ("main", "1", "ridge", "8+")
    ]
    trials = sorted({int(r["labelled"]) for r in worth if r["method"] == "prior"})
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.6), sharey=True, width_ratios=[1.15, 1])
    for row, (set_name, monkey) in enumerate((("main", "Monkey C"), ("second", "Monkey M"))):
        left, right = axes[row]
        for offset, (method, (title, colour, marker, line)) in enumerate(REPAIRS.items()):
            labelled = SHOWN_TRIALS if method in ("prior", "new") else 0
            chosen = [rows[set_name, method, labelled, g] for g in DAY_GROUPS]
            x = [i + 0.07 * (offset - 2) for i in range(len(DAY_GROUPS))]
            mean = [float(r["r2"]) for r in chosen]
            error = [
                [m - float(r["r2_low"]) for m, r in zip(mean, chosen, strict=True)],
                [float(r["r2_high"]) - m for m, r in zip(mean, chosen, strict=True)],
            ]
            left.errorbar(x, mean, error, color=colour, marker=marker, ms=5, lw=1.8,
                          ls=line, elinewidth=0.8, capsize=2, label=title)  # fmt: skip
            if method in ("prior", "new"):
                curve = [float(rows[set_name, method, n, "8+"]["r2"]) for n in trials]
                right.plot(trials, curve, color=colour, marker=marker, ms=5, lw=1.8, ls=line)
            else:
                level = float(rows[set_name, method, 0, "8+"]["r2"])
                right.axhline(level, color=colour, lw=1.8, ls=line)
        title, colour, marker, line = NETWORK
        chosen = [network[set_name, g] for g in DAY_GROUPS]
        x = [i + 0.21 for i in range(len(DAY_GROUPS))]
        mean = [float(r["r2"]) for r in chosen]
        error = [
            [m - float(r["r2_low"]) for m, r in zip(mean, chosen, strict=True)],
            [float(r["r2_high"]) - m for m, r in zip(mean, chosen, strict=True)],
        ]
        left.errorbar(x, mean, error, color=colour, marker=marker, ms=6, lw=1.8,
                      ls=line, elinewidth=0.8, capsize=2, label=title)  # fmt: skip
        right.axhline(float(network[set_name, "8+"]["r2"]), color=colour, lw=1.8)
        labels = [f"{g.replace('-', ' to ')}" for g in DAY_GROUPS[:-1]] + ["29 or more"]
        left.set_xticks(range(len(DAY_GROUPS)), labels)
        right.set_xscale("log")
        right.set_xticks(trials, [str(n) for n in trials[:-1]] + [f"up to\n{trials[-1]}"])
        right.minorticks_off()
        style(left, f"{monkey}: by days between")
        style(right, f"{monkey}: 8 days or more, by labelled trials")
        left.set_ylabel("R² of cursor velocity", color=INK)
    axes[1, 0].set_xlabel(
        f"Days between fitting and testing ({SHOWN_TRIALS} labelled trials)", color=INK
    )
    axes[1, 1].set_xlabel("Labelled trials of the new day", color=INK)
    axes[0, 0].set_ylim(-1.15, 0.95)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", ncols=3, frameon=False, fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    save(figure, "repairs.png")


# Column of drift_relation.csv, title, factor on the value.
DRIFT_PANELS = [
    ("silent_on_one_day", "Electrodes with spikes on\none of the two days only (%)", 100),
    ("direction_change_deg", "Change of preferred\ndirection (degrees)", 1),
    ("profile_change", "Change of correlations with\nother electrodes (1 - r)", 1),
]


def what_drifts_figure():
    """What changes with the electrodes: median over electrodes, mean over pairs."""
    rows = {(r["set"], r["measure"]): r for r in read_csv("drift_relation.csv")}
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.4))
    monkeys = (("main", "Monkey C", "#257de0", "o"), ("second", "Monkey M", "#f47230", "s"))
    for axis, (measure, title, factor) in zip(axes, DRIFT_PANELS, strict=True):
        for offset, (set_name, monkey, colour, marker) in enumerate(monkeys):
            row = rows[set_name, measure]
            x = [i + 0.12 * offset for i in range(1, len(DAY_GROUPS) + 1)]
            mean = [factor * float(row[g]) for g in DAY_GROUPS]
            error = [
                [m - factor * float(row[f"{g}_low"]) for m, g in zip(mean, DAY_GROUPS,
                                                                      strict=True)],
                [factor * float(row[f"{g}_high"]) - m for m, g in zip(mean, DAY_GROUPS,
                                                                       strict=True)],
            ]  # fmt: skip
            axis.errorbar(x, mean, error, color=colour, marker=marker, ms=5, lw=1.8,
                          elinewidth=0.8, capsize=2, label=monkey)  # fmt: skip
            axis.plot(0.12 * offset, factor * float(row["same_day"]), color=colour,
                      marker=marker, ms=5, mfc="white", ls="none")  # fmt: skip
        labels = ["same\nday", "1 to\n7", "8 to\n14", "15 to\n28", "29 or\nmore"]
        axis.set_xticks(range(len(labels)), labels)
        style(axis, title)
        axis.set_ylim(bottom=-0.02 * axis.get_ylim()[1])
    axes[1].set_xlabel("Days between (same day: odd against even trials)", color=INK)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", ncols=2, frameon=False, fontsize=8.5)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save(figure, "what_drifts.png")


def main():
    drift_figure()
    what_drifts_figure()
    repairs_figure()


if __name__ == "__main__":
    main()
