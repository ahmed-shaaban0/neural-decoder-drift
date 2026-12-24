"""Draw figures/drift.png from results/drift_summary.csv."""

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


def main():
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
    out = ROOT / "figures" / "drift.png"
    out.parent.mkdir(exist_ok=True)
    figure.savefig(out, dpi=200, facecolor="white", metadata={"Software": None})
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
