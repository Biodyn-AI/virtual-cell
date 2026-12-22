"""Plot the change in RNA forecast error for genes below the earlier replication threshold."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("Florida", "Grenoble", "RIKEN", "Berkeley", "Houston")


def plot(report_path, update_path, output):
    with gzip.open(report_path) as stream:
        report = json.load(stream)
    with gzip.open(update_path) as stream:
        sequential = json.load(stream)
    updated = sequential["scenarios"][sequential["primary"]]["study"]["updated"]
    previous = set(report["previous_replicated"])
    additional = set(updated["replicated"]) - previous
    records = updated["genes"]
    genes = sorted(records.keys() - previous, key=lambda gene: (gene not in additional, gene))
    gains = np.array([[records[gene]["study_gains"].get(study, np.nan) for study in STUDIES]
                      for gene in genes])
    palette = ListedColormap(["#914b25", "#d9986c", "#f1efeb", "#86c5bb", "#207c74"])
    palette.set_bad("#d4d8dc")
    bounds = [-100, -.15, -.05, .05, .15, 100]
    fig, ax = plt.subplots(figsize=(8.4, 9.1))
    fig.subplots_adjust(left=.205, right=.82, top=.856, bottom=.115)
    ax.imshow(gains, cmap=palette, norm=BoundaryNorm(bounds, palette.N), aspect="auto")
    ax.set_xticks(range(len(STUDIES)), STUDIES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(genes)), genes)
    ax.tick_params(length=0, pad=7, labelsize=10)
    ax.set_xticks(np.arange(len(STUDIES) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(genes) + 1) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    for i, gene in enumerate(genes):
        for j, change in enumerate(gains[i]):
            label = "—" if np.isnan(change) else f"{change:+.2f}"
            if abs(change) < .005:
                label = "0.00"
            color = "white" if abs(change) >= .15 else "#132725"
            ax.text(j, i, label, ha="center", va="center", fontsize=8.5, color=color)
        ax.annotate(str(records[gene]["wins"]), (1, i), xycoords=("axes fraction", "data"),
                    xytext=(32, 0), textcoords="offset points", ha="center", va="center",
                    weight="bold" if gene in additional else "normal", fontsize=10)
    ax.annotate("Study wins", (1, 1), xycoords="axes fraction", xytext=(32, 8),
                textcoords="offset points", ha="center", va="bottom", fontsize=10)
    if 0 < len(additional) < len(genes):
        ax.axhline(len(additional) - .5, color="#203835", linewidth=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.06, .978, "How the remaining RNA predictions transferred", fontsize=18,
             weight="bold", va="top")
    fig.text(.06, .936, "Change in absolute error versus constant RNA (log₂). Positive values favor the model.",
             fontsize=10, va="top")
    fig.text(.06, .907, "Houston uses the thirteen-study model. The final column counts wins across the full study history.",
             fontsize=10, va="top")
    fig.text(.06, .083, "Genes above the line reached two study wins. A win requires an unrounded gain > 0.05 log₂.",
             fontsize=9)
    fig.text(.06, .056, "Gray dashes indicate unavailable measurements. Houston uses a starting reference in place of a concurrent control.",
             fontsize=9)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "results/rna_independent_replication_update.json.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/MCF10A_REMAINING_RNA_TRANSFER.png")
    parser.add_argument("--update", type=Path, default=ROOT / "results/rna_augmented_sequential_replication.json.gz")
    options = parser.parse_args()
    plot(options.report, options.update, options.output)
