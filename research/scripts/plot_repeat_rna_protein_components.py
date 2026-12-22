"""Plot matched changes in absolute error from saved RNA and protein score files."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

repo = Path(__file__).resolve().parents[1]
results = repo / "results"


def read_scores(name):
    with gzip.open(results / name, "rt") as source:
        return json.load(source)


def improvement(score, candidate, reference):
    gain = score["pooled_mae"][reference] - score["pooled_mae"][candidate]
    return gain, score["gain_interval95"][reference]


def draw_panel(axis, heading, entries):
    axis.set_title(heading, loc="left", fontsize=12, weight="bold", pad=10)
    axis.axvline(0, color="#3f4b52", linewidth=1)
    for position, (label, gain, bounds, color) in enumerate(entries):
        x = 100 * gain
        low, high = 100 * np.asarray(bounds)
        axis.errorbar(x, position, xerr=[[x - low], [high - x]], fmt="o", markersize=6,
                      capsize=3, linewidth=1.6, color=color)
    axis.set_yticks(range(len(entries)), [row[0] for row in entries], fontsize=10)
    axis.invert_yaxis()
    axis.set_ylim(len(entries) - .55, -.55)
    axis.set_xlim(-1.3, 2.45)
    axis.xaxis.set_major_locator(MultipleLocator(1))
    axis.grid(axis="x", linestyle=":", color="#d3d8dc")
    axis.tick_params(length=0, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)


if __name__ == "__main__":
    rna = json.loads((results / "repeat_rna_anchor_ablation.json").read_text())
    development, external = "#697985", "#006e75"
    rna_rows = []
    for lab in ("Basel", "Melbourne", "Munich", "Dallas", "Bethesda"):
        row = rna[lab]["remove_anchor"]
        rna_rows.append((lab, row["gain"], row["interval"], external if lab == "Bethesda" else development))
    yale = read_scores("repeat_turnover_early_retention_yale.json.gz")["primary"]
    gap = yale["pooled_mae"]["nominee"] - yale["pooled_mae"]["rate_weight/1.0"]
    bounds = -np.asarray(yale["gain_interval95"]["rate_weight/1.0"])[::-1]
    protein_rows = [("Yale · 4 and 12 h", gap, bounds, external)]
    ghent = read_scores("repeat_turnover_ghent_recent_slope.json.gz")["primary"]
    protein_rows.append(("Ghent · 4 and 12 h", *improvement(ghent, "nominee/recent_rate", "rate_weight/0.0"), external))
    other = read_scores("repeat_turnover_elapsed_transport.json.gz")["studies"]
    for lab, label in (("munich", "Munich · 3 and 10 h"), ("zurich", "Zürich · 4 and 14 h")):
        protein_rows.append((label, *improvement(other[lab]["all"], "recent_rate", "rate_weight/0.0"), development))
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.7), sharex=True, gridspec_kw={"height_ratios": [5, 4]})
    draw_panel(axes[0], "RNA decay as a starting point for regression", rna_rows)
    draw_panel(axes[1], "Recent protein turnover versus a single rate", protein_rows)
    axes[1].set_xlabel("Reduction in mean absolute error (percentage points)", labelpad=10)
    legend = [Line2D([], [], color=color, marker="o", linestyle="none", label=label)
              for color, label in ((external, "Forecasts frozen before readout"),
                                    (development, "Development or retrospective"))]
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.subplots_adjust(left=.24, right=.95, bottom=.21, top=.92, hspace=.5)
    for extension in ("png", "pdf"):
        fig.savefig(results / "figures" / ("repeat_rna_protein_components." + extension), dpi=190,
                    metadata={"Title": "Contribution of physical RNA and protein forecasts"})
    plt.close(fig)

