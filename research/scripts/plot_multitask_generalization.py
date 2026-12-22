"""Plot the same learning rule against each task's conventional reference and strongest rival."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def assemble(results):
    def read(name):
        return json.loads((results / f"multitask_{name}_scores.json").read_text())

    rows = []
    def add(label, n, scores, key, reference, comparator=None):
        rival = comparator or min((k for k in scores if k != key), key=scores.get)
        rows.append((label, n, scores[key] / scores[reference], scores[rival] / scores[reference]))

    for file, label in (("drug", "Drug sensitivity · GDSC2"), ("drug_replication", "Drug sensitivity · GDSC1")):
        panel = read(file)
        add(label, str(panel["held"]) + " donors", {k: v["mae"] for k, v in panel["scores"].items()},
            "shared_landmark", "median")
    panel = read("protein")
    add("Protein abundance · ProCan", "102 donors",
        {k: v["standardized_mae"] for k, v in panel["methods"].items()}, "shared_landmark", "median")
    for file, arm, title in (("time", "cornwell_DMSO", "CDK2 · after birth"),
                             ("time_quiescence", "Mitogen+DMSO", "CDK2 · after quiescence")):
        panel = read(file)["panels"][arm]
        panel = panel.get("source_only", panel)
        add(title, str(panel["complete"]) + " cells", {k: v["mae"] for k, v in panel["methods"].items()},
            "shared_landmark", "persistence")
    for file, tracer, title in (("carbon", "G", "TCA labeling · glucose"), ("carbon", "Q", "TCA labeling · glutamine"),
                                ("amino", "G", "Amino acid labeling · glucose")):
        panel = read(file)[tracer]
        add(title, str(panel["held_groups"]) + " donors", panel["mean_total_variation"], "shared_landmark", "early_carry")
    return rows


def render(results, output):
    rows = assemble(results)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    fig.subplots_adjust(left=.35, right=.95, top=.78, bottom=.22)
    y = np.arange(len(rows))[::-1]
    ax.axvline(1, color="#617078", linewidth=1.1, linestyle="--")
    for (name, count, shared, rival), yy in zip(rows, y):
        ax.plot([shared, rival], [yy, yy], linewidth=1.8, color="#a6b0b4", zorder=1)
        ax.scatter(shared, yy, marker="o", s=65, color="#087e79", edgecolor="white", linewidth=.7, zorder=2)
        ax.scatter(rival, yy, s=43, marker="D", facecolor="none", edgecolor="#9f4821", linewidth=1.6, zorder=3)
    ax.set_yticks(y, [f"{name}  ({count})" for name, count, *_ in rows], fontsize=10)
    ax.set_xscale("log")
    ticks = [.4, .5, .75, 1, 1.5, 2, 3]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(.38, 3.1)
    ax.set_ylim(-.6, len(rows)-.4)
    ax.set_xlabel("Prediction error divided by reference error   (lower is better)", labelpad=9, fontsize=11)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.grid(axis="x", alpha=.13)
    for edge in ax.spines.values():
        edge.set_visible(False)
    fig.text(.035,.945,"How far does the landmark model transfer?", fontsize=18, weight="bold", color="#16333b")
    legend = [Line2D([0],[0], marker="o", linestyle="", color="#087e79", label="Shared learning rule"),
              Line2D([0],[0], marker="D", linestyle="", markerfacecolor="none",
                     markeredgecolor="#9f4821", label="Lowest-error competing method"),
              Line2D([0],[0], linestyle="--", color="#617078", label="Reference")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.027,.916), ncol=3, frameon=False, fontsize=10)
    fig.text(.035,.088,"Reference = historical target median for drugs and proteins, or the last early measurement for temporal tasks.", fontsize=9)
    fig.text(.035,.045,"Competing methods use each study’s recorded input budget. Some include tissue. Donor cohorts can overlap across endpoints.", fontsize=9)
    for ext in (".pdf", ".png"):
        fig.savefig(output.with_suffix(ext), dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(args.results, args.output)
