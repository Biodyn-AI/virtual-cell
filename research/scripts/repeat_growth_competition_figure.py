"""Plot paired all-competitor margins for the two fixed growth nominees on each scale."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHODS = {
    "fusion/landmark/0.75": "Kinetic + landmark",
    "reliability/group/0.25": "Quarter correction",
}
LABS = {
    "London-PARP": "London",
    "Vanderbilt-Burnette": "Vanderbilt",
    "Austin-Allee": "Austin",
    "Sartorius-LIVECell": "Sartorius",
}


def margins(family, record, scale):
    for site, table in record["sites"].items():
        for name in METHODS:
            if family == 23:
                stats = table[name][scale]
                gain = stats["strongest_other_mae"] - stats["mae"]
                limits = stats["all_other"]
            else:
                key = "log_change" if scale == "log2" else scale
                stats = table[key]["nominees"][name]
                gain = stats["point_advantage"]
                limits = stats["paired_all"]
            yield site, name, gain, limits


def plot(stage, family, output):
    record = json.loads(
        (
            stage
            / ("development_extension/scores.json" if family == 23 else "scores.json")
        ).read_text()
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    colors = {"fusion/landmark/0.75": "#005f73", "reliability/group/0.25": "#a54b13"}
    for ax, scale, unit in zip(
        axes,
        ("log2", "absolute_count"),
        ("Absolute log₂ growth error", "Absolute nuclear-count error"),
    ):
        labels = []
        for n, (site, name, gain, limits) in enumerate(margins(family, record, scale)):
            y = -n - (0.25 if n > 1 else 0)
            labels.append((y, LABS[site] + " · " + METHODS[name]))
            c = colors[name]
            ax.plot(
                [limits["lower95"], limits["upper95"]],
                [y, y],
                color=c,
                lw=2.2,
                solid_capstyle="round",
            )
            ax.scatter(
                limits["adjusted_lower"],
                y,
                marker="|",
                s=70,
                color=c,
                linewidths=1.5,
                zorder=3,
            )
            ax.scatter(gain, y, color=c, s=35, zorder=4)
        ax.axvline(0, color="#5e6267", ls="--", lw=1.0, zorder=0)
        ax.axhline(-1.6, color="#dce0e2", lw=0.8, zorder=0)
        ax.set_title(unit, fontsize=11, loc="left")
        ax.set_yticks([y for y, _ in labels], [s for _, s in labels], fontsize=9)
        ax.set_ylim(-3.85, 0.55)
        ax.margins(x=0.07)
        ax.grid(axis="x", lw=0.5, color="#e1e4e6")
        ax.tick_params(axis="both", length=0, pad=5, labelsize=8.5)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#a1a5a8")
    exposure = "drug-exposed" if family == 23 else "untreated"
    fig.suptitle(
        "72-hour forecasts in " + exposure + " human cell cultures",
        x=0.025,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="semibold",
    )
    fig.text(
        0.025,
        0.88,
        "Positive values favor the nominated forecast over its strongest equal-input competitor.",
        fontsize=9.5,
    )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color="#34383a",
            label="Observed gain",
            markersize=5,
        ),
        Line2D([0], [0], color="#34383a", lw=2, label="Paired 95% interval"),
        Line2D(
            [0],
            [0],
            marker="|",
            linestyle="",
            color="#34383a",
            label="Multiplicity-adjusted lower bound",
            markersize=9,
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower left",
        bbox_to_anchor=(0.018, 0.025),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.26, right=0.985, bottom=0.22, top=0.75, wspace=0.17)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("family", type=int, choices=[23, 28])
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    plot(a.stage, a.family, a.output)
