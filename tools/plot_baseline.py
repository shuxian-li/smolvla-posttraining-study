"""Build two figures from the same paired rows used in the offline replay."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.baseline.analysis import PATHS, RESULTS, group_rows, tally

INK, SLATE, BLUE, GREEN, RED = "#162C42", "#677D95", "#2366B0", "#007969", "#B84026"


def read_table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def frame(title, subtitle):
    fig, ax = plt.subplots(figsize=(11.4, 5.45), dpi=145)
    fig.subplots_adjust(left=.07, right=.98, top=.71, bottom=.145)
    fig.text(.07, .918, title, color=INK, size=18, weight="bold")
    fig.text(.07, .853, subtitle, color="#42596D", size=11.3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7ED", lw=.85)
    ax.tick_params(axis="both", length=0, pad=8, colors=INK, labelsize=10.5)
    for edge in ax.spines.values():
        edge.set_visible(False)
    return fig, ax


def finish(fig, ax, output, columns):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), frameon=False, borderaxespad=0,
              labelcolor=INK, ncol=columns, columnspacing=2.1, fontsize=10.4, handlelength=2.1)
    fig.savefig(output, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def rates(output):
    groups = group_rows(read_table("paired.csv"))
    labels = {"all": "All commands", "zh": "Chinese", "en": "English paraphrases", "official": "Standard English"}
    cells = [tally(groups[key]) for key in labels]
    fig, ax = frame("Pick-and-place success by instruction type",
                    "Three LIBERO Object tasks  /  Five initial states per task  /  Two noise settings per instruction")
    for i, (arm, title, color) in enumerate(zip(PATHS, ("P0 direct", "E9 direct", "E9 decision + English rewrite"),
                                              (SLATE, BLUE, GREEN))):
        x = [j + .244 * (i - 1) for j in range(len(cells))]
        y = [r[arm] * 100 / r["n"] for r in cells]
        bars = ax.bar(x, y, width=.213, color=color, label=title)
        ax.bar_label(bars, labels=[f"{v:.1f}%" if v not in (0, 100) else f"{v:.0f}%" for v in y],
                     color=INK, padding=4, size=10.1, weight="medium")
    ax.set_xticks(range(len(cells)), [f"{label}\n(n = {row['n']})" for label, row in zip(labels.values(), cells)])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.margins(x=.025)
    finish(fig, ax, output / "p0-comparison.png", 3)


def trajectory(output):
    log = read_table("trajectory.csv")
    fig, ax = frame("A drop during the salad dressing transfer",
                    "Condition c0027  /  Same start and noise  /  First 5.3 seconds  /  Vertical position in cm")
    series = [("P0", "target_z_cm", "P0 direct", SLATE, "-", 4.5),
              ("E9_RAW", "target_z_cm", "E9 direct", BLUE, "--", 2.4),
              ("E9_FINAL", "target_z_cm", "E9 rewrite", RED, "-", 2.6),
              ("E9_FINAL", "eef_z_cm", "Gripper with E9 rewrite", GREEN, ":", 2.6)]
    for arm, field, title, color, style, width in series:
        selected = [r for r in log if r["model"] == arm and int(r["step"]) <= 106]
        ax.plot([float(r["t_seconds"]) for r in selected], [float(r[field]) for r in selected],
                label=title, color=color, lw=width, ls=style)
    ax.axvspan(3.8, 4, color="#F9E2D9", zorder=-1)
    lo, hi = [row for row in selected if int(row["step"]) in (76, 80)]
    y = [float(row["target_z_cm"]) for row in (lo, hi)]
    ax.scatter([3.8, 4], y, c=RED, s=42, zorder=5)
    ax.annotate(f"Object fell {y[0]-y[1]:.1f} cm\nin 0.20 seconds", xy=(3.91, 14), xytext=(4.13, 12.6),
                arrowprops={"arrowstyle": "-", "color": RED}, color=RED, fontsize=10.4, weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_xlim(0, 5.3)
    ax.set_ylim(0, 33)
    ax.set_xlabel("Elapsed simulation time (s)", color=INK, labelpad=8)
    finish(fig, ax, output / "p0-trajectory.png", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rates(args.output)
    trajectory(args.output)
