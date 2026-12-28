"""Render the README figure from the released summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from verify_results import ROOT, read_json


def main():
    closed = read_json("closed-loop.json")["metrics"]
    dpo = read_json("dpo-ablation.json")["comparisons"]["repair_dpo_vs_repair_sft"]
    labels = ["Raw instruction", "Standard English reference",
              "Generated rewrite (original interface)", "Generated rewrite (trimmed interface)"]
    routes = ("raw_success", "gold_en_success", "pipeline_success", "trim_success")
    counts = [closed[route]["count"] for route in routes]
    rates = [100 * count / closed[route]["total"] for count, route in zip(counts, routes)]
    colors = ("#66788e", "#99a6b8", "#5480b9", "#148066")
    fig, (simulation, text) = plt.subplots(
        1, 2, figsize=(13, 3.7), gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained"
    )
    bars = simulation.barh(labels, rates, color=colors, height=0.58)
    simulation.invert_yaxis()
    simulation.bar_label(bars, [f"{count}/390" for count in counts], padding=5)
    simulation.set(title="LIBERO Object goal success", xlabel="Success rate", xlim=(0, 115))
    simulation.set_xticks([0, 25, 50, 75, 100])
    simulation.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    simulation.grid(axis="x", color="#dce4ed", alpha=0.9)

    center = 100 * dpo["delta_rate"]
    lower, upper = [100 * endpoint for endpoint in dpo["paired_rate_ci95"]]
    text.axvline(0, linestyle="--", color="#66788e", linewidth=1)
    text.errorbar(center, 0.55, xerr=[[center - lower], [upper - center]], fmt="o",
                  color="#148066", linewidth=2.5, capsize=5)
    text.text(center, 0.72, f"{center:+.2f} pp", ha="center", color="#125d4c", weight="semibold")
    text.text(center, 0.39, "95% family/template cluster interval", ha="center", fontsize=9, color="#4a5669")
    text.text(0.02, 0.12, "False executions: 5 vs. 0 / 108 negative judgments",
              transform=text.transAxes, fontsize=9, color="#4a5669")
    text.set(title="Text-only DPO vs. matched SFT", xlabel="Paired core fidelity difference (pp)",
             xlim=(min(lower - 1, -2), upper + 1), ylim=(0, 1), yticks=[])
    for axis in (simulation, text):
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#c9d3df")
        axis.tick_params(axis="both", length=0)
    destination = ROOT / "assets" / "results-overview.png"
    destination.parent.mkdir(exist_ok=True)
    fig.savefig(destination, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Rendered {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
