"""Plot first-day-anchored DNA synthesis forecasts against mammary-cluster measurements."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(scores, destination):
    with gzip.open(scores, "rt") as file:
        saved = json.load(file)
    hours = saved["hours"]
    fig, axes = plt.subplots(2, 3, figsize=(9.1, 5.5), sharex=True, sharey=True)
    colors = {"native": "#007b78", "prior": "#b76316", "control": "#969da7", "observed": "#202831"}
    for i, position in enumerate(("interior", "peripheral")):
        for j, dose in enumerate(("0.1", "1.0", "10.0")):
            ax = axes[i, j]
            curves = saved["primary_pulse_predictions"][f"{dose}/{position}"]
            observed = saved["observed_pct"][dose][position]
            ax.plot(hours, curves["24h/persistence"], ":", lw=1.7, color=colors["control"], label="Carry 24 h forward")
            ax.plot(hours, curves["24h_scale/old_observer_running_max/dose_daughters"], "--", lw=2,
                    color=colors["prior"], label="Earlier RB model")
            ax.plot(hours, curves["24h_change/native_gamma/dose_daughters"], lw=2.2, color=colors["native"],
                    label="Distributed entry model")
            ax.plot(hours, observed, "o-", lw=1.4, markersize=5, color=colors["observed"], label="Measured BrdU")
            ax.set(xticks=hours, xlim=(20,76), ylim=(-2,102), yticks=[0,25,50,75,100])
            ax.grid(axis="y", lw=.5, alpha=.23)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"{float(dose):g} ng/mL EGF", fontsize=12, fontweight="medium", pad=9)
            if j == 0:
                ax.set_ylabel(("Cluster interior" if i == 0 else "Cluster edge") + "\nBrdU-positive cells (%)", fontsize=9)
    fig.subplots_adjust(left=.115, right=.98, bottom=.18, top=.77, hspace=.19, wspace=.14)
    fig.text(.115, .948, "DNA synthesis after growth-factor restoration", size=16, weight="semibold")
    fig.text(.115, .898, "MCF10A cell clusters  •  All forecasts start at the measured 24-hour fraction", size=10)
    fig.text(.55,.105,"Hours after EGF addition", ha="center", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], ncol=4, loc="lower center", frameon=False,
               fontsize=9, columnspacing=1.5, bbox_to_anchor=(.52,.015))
    fig.savefig(destination, dpi=165, metadata={"Software":"Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.scores, args.output)
