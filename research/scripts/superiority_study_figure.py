"""Summarize selected same-input contrasts from the four domain scorecards."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter


def rows(folder):
    def read(name):
        return json.loads((folder / f"superiority_{name}.json").read_text())

    out = []

    def add(domain, name, active, rival, interval=None):
        out.append(
            (
                domain,
                name,
                100 * (rival - active) / rival,
                None if interval is None else 100 * np.asarray(interval) / rival,
            )
        )

    drug = read("drug_summary")
    d = drug["prism_pooled"]
    add(
        "Drug response",
        "PRISM, pooled held families",
        d["candidate_mae"],
        d["best_mae"],
        d["ci95"],
    )
    d = drug["gdsc2"]
    add(
        "Drug response",
        "GDSC2, new receiving lines",
        d["candidate"]["mae"],
        d["best_mae"],
        d["ci95"],
    )
    protein = read("protein_scores")
    for group, d in protein["rppa"]["arms"].items():
        add(
            "Protein abundance",
            "ProCan, group " + group,
            d["errors"]["transfer_stack"],
            d["errors"][d["strongest"]],
            d["interval_strongest"],
        )
    d = protein["frejno_gluc"]
    # This bank explicitly retains the equal mixture as a competitor.
    add(
        "Protein abundance",
        "Frejno, GluC",
        d["mae"]["target_meta"],
        d["mae"]["equal_meta"],
        d["gains"]["equal_meta"]["ci95"],
    )
    d = protein["shi"]["arms"]["all"]
    add(
        "Protein abundance",
        "Shi, fourth laboratory",
        d["mae"]["equal_meta"],
        d["mae"][d["best"]],
        d["ci_reselected"],
    )
    time = read("time_scores")
    for key, label in (
        ("pack4c", "Stanford, palbociclib panel"),
        ("packs4d", "Stanford, ribociclib panel"),
    ):
        d = time["mcf10a"][key]
        add(
            "Cell dynamics",
            label,
            d["mae"],
            d["strongest_mae"],
            d["ci95_gain_to_strongest"],
        )
    for key, label in (("phase_p21", "RPE1 p21, phase matched"),):
        d = time["phase"][key]
        add("Cell dynamics", label, d["mae"], d["competing_mae"], d["interval_gain"])
    carbon = read("carbon_scores")
    for k, label in (
        ("glucose", "Lung cells, glucose"),
        ("glutamine", "Lung cells, glutamine"),
        ("amino", "Lung cells, amino acids"),
        ("compartment", "HeLa, subcellular tracing"),
    ):
        d = carbon["reserve_" + k]
        add(
            "Isotope labeling",
            label,
            d["scores"]["carbon_pool_stack"],
            d["scores"][d["best_competitor"]],
            d["compared"].get("ci95_reselect"),
        )
    return out


def draw(folder):
    records = rows(folder)
    fig, ax = plt.subplots(figsize=(11.6, 7.8))
    fig.subplots_adjust(left=0.4, right=0.88, bottom=0.15, top=0.89)
    colors = {
        "Drug response": "#13676a",
        "Protein abundance": "#315386",
        "Cell dynamics": "#86532e",
        "Isotope labeling": "#685781",
    }
    ax.axvline(0, color="#161f26", lw=1)
    prev = None
    for i, (domain, label, point, interval) in enumerate(records):
        if prev is not None and domain != prev:
            ax.axhline(i - 0.5, color="#d8dee1", lw=0.8)
        prev = domain
        if interval is not None:
            ax.plot(
                interval, [i, i], color=colors[domain], solid_capstyle="round", lw=2
            )
        ax.scatter(
            point,
            i,
            s=42,
            edgecolor="white",
            linewidth=0.7,
            color=colors[domain],
            zorder=3,
        )
        ax.text(
            1.025,
            i,
            f"{point:+.3f}%" if abs(point) < 0.01 else f"{point:+.2f}%",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(range(len(records)), [f"{a}  ·  {b}" for a, b, _, _ in records])
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=0.4, linscale=0.75)
    ticks = [-100, -30, -10, -3, -1, 0, 1, 3]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in ticks]))
    ax.set_xlim(-160, 5)
    ax.grid(axis="x", color="#dee2e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_xlabel(
        "Difference in error as % of the strongest comparator’s observed error",
        labelpad=12,
    )
    fig.text(
        0.035,
        0.956,
        "Where do the models beat their strongest competitor?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.914,
        "Selected held comparisons  ·  Positive values favor the designated model",
        fontsize=11,
        color="#34424c",
    )
    fig.text(
        0.035,
        0.042,
        "Bars show paired 95% intervals on the same error scale. A single cell line has no donor interval.\nThe scale expands small differences near zero. Studies and outcomes may share cell lines.",
        fontsize=8.5,
        color="#45515a",
    )
    fig.savefig(folder / "figures/superiority_task_comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parents[1] / "results")
