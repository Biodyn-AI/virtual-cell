"""Show how the same spatial morphology predictor transfers to seven receiving laboratories."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    studies = [
        (
            "repeat_painting_confirmation_c.json",
            [(8, "JUMP 8"), (1, "JUMP 1")],
            "U2OS · C",
        ),
        (
            "repeat_painting_confirmation_d.json",
            [(2, "JUMP 2"), (3, "JUMP 3")],
            "U2OS · D",
        ),
        (
            "repeat_painting_eu_all_scores.json",
            [(22, "IMTM"), (23, "MEDINA"), (24, "USC")],
            "HepG2",
        ),
    ]
    rows = []
    for file, sites, study in studies:
        scores = json.loads((results / file).read_text())
        for s, name in sites:
            site = scores[str(s)]
            v = site["evaluations"]["spatial/tail_spatial_stack"]
            scale = 100 / v["best_mae"]
            interval = (
                np.array(v["uncertainty"]["scaffold_donor_receiver_plates"]["ci95"])
                * scale
            )
            rows.append(
                (
                    name,
                    study,
                    site["scored"],
                    v["rank"],
                    site["methods"],
                    v["gain"] * scale,
                    interval,
                )
            )
    fig, ax = plt.subplots(figsize=(8, 4.35))
    fig.subplots_adjust(left=0.27, right=0.80, top=0.75, bottom=0.18)
    color = "#185c72"
    ax.axvline(0, color="0.35", lw=1, ls="--")
    for j, (name, study, count, rank, methods, estimate, (low, high)) in enumerate(
        rows
    ):
        ax.plot([low, high], [j, j], lw=2.2, color=color, solid_capstyle="round")
        ax.scatter(estimate, j, color=color, s=32, zorder=3)
        ax.text(
            1.04,
            j,
            f"{rank} / {methods}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.set_yticks(
        range(len(rows)), [f"{name}   |   {study}" for name, study, *_ in rows]
    )
    ax.set_ylim(len(rows) - 0.6, -0.65)
    ax.set_xlim(
        min(min(row[-1]) for row in rows) * 1.09,
        max(2, max(max(row[-1]) for row in rows) * 1.35),
    )
    ax.set_xlabel(
        "Reduction in mean absolute error versus the strongest rival (%)",
        fontsize=10,
        labelpad=9,
    )
    ax.tick_params(axis="both", length=0, labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("0.75")
    fig.text(
        0.04,
        0.94,
        "One frozen cell-shape predictor across seven laboratories",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.04,
        0.865,
        "Eight held cell-body measurements per compound. Positive values favor the spatial predictor.",
        fontsize=9,
    )
    ax.text(1.04, 1.05, "Rank", transform=ax.transAxes, fontsize=9, weight="bold")
    fig.text(
        0.04,
        0.045,
        "95% intervals resample scaffolds and donor and receiving plates. The strongest rival is reselected in each draw.",
        fontsize=8,
        color="0.25",
    )
    folder = results / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(
            folder / f"repeat_painting_crosslab.{ext}", dpi=190, facecolor="white"
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
