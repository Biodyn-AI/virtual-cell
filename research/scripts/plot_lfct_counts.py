"""Compare 48-hour MCF10A field counts with phase and donor forecasts."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_fields(directory, name):
    with gzip.open(directory / f"lfct_{name}.json.gz", "rt") as source:
        return json.load(source)["fields"]


def plot(directory, destination):
    initial = load_fields(directory, "healthy_count_scores")
    donors = load_fields(directory, "empirical_comparison")
    held = load_fields(directory, "a1_count_scores")["FLD_102"]
    rows = []
    for field, record in sorted(initial.items()):
        median = donors[field]["outputs"]["same_condition_median_ratio"]["forecasts"][-1]
        rows.append((record["group_id"].split("_")[-1], record, median))
    # This is the comparator frozen before A1 outcomes were opened.
    rows.append(("A1", held, held["scores"]["held_median_ratio"]["forecast"][-1]))

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fig.subplots_adjust(left=.13, right=.97, bottom=.21, top=.72)
    fig.text(.09, .92, "How many nuclei are visible at 48 hours?", fontsize=17, weight="semibold")
    fig.text(.09, .855, "Seven MCF10A wells from one plate, forecast from the first 24 hours", fontsize=11)
    ax.axhspan(5.55, 6.45, color="#eaf2f5", zorder=0)
    for i, (_, record, median) in enumerate(rows):
        measured = record["observed"][-1]
        phase = record["scores"]["Araujo_prefix_density_closed"]["forecast"][-1]
        ax.plot(measured, i - .18, "o", ms=6, color="#182631", label="Measured" if i == 0 else None)
        ax.plot(phase, i, "D", ms=5.8, color="#007576", label="Phase model" if i == 0 else None)
        ax.plot(median, i + .18, "s", ms=6, mfc="white", mec="#a6520b", mew=1.8,
                label="Median of other wells" if i == 0 else None)
    ax.set(yticks=range(len(rows)), yticklabels=[row[0] for row in rows], ylim=(6.55, -.55),
           xlim=(5, 25.3), xticks=[5, 10, 15, 20, 25], xlabel="Nuclei in the microscope field")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d1d9da", linewidth=.7)
    ax.legend(loc="lower left", bbox_to_anchor=(-.015, 1.02), ncol=3, frameon=False, fontsize=9)
    fig.text(.09, .055, "A1 was held back until after the phase model was selected in the other six wells.",
             fontsize=9, color="#354854")
    fig.savefig(destination, dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results, args.output)
