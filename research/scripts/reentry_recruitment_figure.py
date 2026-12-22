"""Plot donor recruitment and acquisition-level held EGF and refeed outcomes."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def report(folder, out):
    def read(name):
        path = folder / name
        return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text())
    base = read("reentry_recruitment_frozen.json.gz")
    kim = read("rb_phase_refeed_validation.json")["markers"]
    receivers = read("reentry_contact_exposure_scores.json.gz")
    navy, accent, green, gray = "#263c56", "#b04d22", "#007f75", "#62676c"
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.75), constrained_layout=True)
    ax = axs[0]
    t = np.array(base["hours"])
    valid = t <= 24
    for line, label, color, style in [(base["unmonotonized_original"]["Kim"], "Instantaneous RB", gray, "--"),
            (base["pRB"]["Kim/native_gamma"], "Distributed RB", accent, "-"), (base["pRB"]["Kim/clock_logistic"], "Logistic clock", green, ":")]:
        ax.plot(t[valid], np.array(line)[valid], color=color, linestyle=style, linewidth=1.8, label=label)
    ax.scatter(kim["hours"], kim["percent"], color=navy, marker="o", label="Measured", s=19, zorder=4)
    ax.set(xlabel="Hours after full-medium restoration", ylabel="RB-positive cells (%)", title="MCF10A donor time course", xlim=(0, 24), ylim=(0, 100))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax = axs[1]
    dense = receivers["panels"]["dense_24h"]
    doses = np.array(dense["dose_ng_ml"][:-1])
    for i, (label, marker, color) in enumerate([("Edge", "o", accent), ("Interior", "s", green)]):
        ax.plot(doses, dense["comparison"][receivers["primary"]]["percent"][i][:-1], color=color, linewidth=1.8, label=label+" model")
        ax.scatter(doses, dense["measured_percent"][i][:-1], color=color, marker=marker, s=31,
                   facecolor="white", linewidth=1.3, label=label+" measured", zorder=4)
    ax.set(xlabel="EGF added (ng/mL, log scale)", ylabel="BrdU-positive cells (%)", title="Separate 24 h dose experiment", xscale="log", ylim=(0, 52))
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax = axs[2]
    ref = receivers["panels"]["replace_48h"]
    pos = np.arange(2)
    for dx, line, label, color in [(-.17, ref["measured_percent"], "Measured", navy), (.17, ref["comparison"][receivers["primary"]]["percent"], "EGF exposure model", accent)]:
        vals = np.array(line)[:,0]
        bars = ax.bar(pos+dx, vals, .32, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set(xlabel="Location in the epithelial cluster", ylabel="BrdU-positive cells (%)", title="48 h with EGF replaced at 24 h",
           xticks=pos, xticklabels=["Edge", "Interior"], ylim=(0, 52))
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    for ax in axs:
        ax.grid(axis="y", color="#e8ebed")
        ax.set_axisbelow(True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    options = p.parse_args()
    report(options.results, options.output)
