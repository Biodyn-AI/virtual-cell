"""Plot the two laboratory panels at their original physical sampling levels."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(path, output):
    panels = json.loads(path.read_text())["panels"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), layout="constrained")
    key = "hourly/adaptive/capacity_plus_calibrated_drift"
    items = [
        (axes[0], "seattle", "Seattle · individual colonies",
         ["Mar 2020\nlarge", "Mar 2020\nmedium", "Mar 2020\nsmall", "Jul 2023\ncontrol"],
         "curve/matern_4.0_0.01/level", "Matérn curve"),
        (axes[1], "leiden", "Leiden · means of six wells per date",
         ["19 Jun\n2020", "26 Jun\n2020", "3 Jul\n2020"],
         "landmark/local/ridge_10.0/direct", "Ridge regression")
    ]
    for ax, site, title, labels, rival, rival_label in items:
        if site == "seattle":
            rows = panels[site]["specimens"]
            measured, forecast, other = ([r[k] for r in rows] for k in ("change_24_36", key, rival))
        else:
            rows = panels[site]["by_date"].values()
            measured = [r["change_24_36"] for r in rows]
            forecast, other = ([r["models"][k]["forecast_mean"] for r in rows] for k in (key, rival))
        x = np.arange(len(labels))
        for xi, target, a, b in zip(x, measured, forecast, other, strict=True):
            ax.plot([xi, xi], [min(target, a, b), max(target, a, b)], color="#b9c3c4", zorder=1, lw=2)
        ax.scatter(x, measured, s=58, marker="o", facecolor="#233239", label="Observed", zorder=5)
        ax.scatter(x - 0.055, forecast, s=68, marker="D", facecolor="#cf562d", edgecolors="white", label="Hourly model", zorder=4)
        ax.scatter(x + 0.055, other, s=85, marker="^", facecolor="#187f87", edgecolors="white", label=rival_label, zorder=3)
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlim(-0.45, len(x) - .55)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e5e5", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.37), ncols=3, frameon=False, fontsize=8,
                  columnspacing=0.8, handlelength=0.9)
    axes[0].set_ylabel("Log₂ change in visible nuclei, 24–36 h")
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("physical_errors", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    plot(args.physical_errors, args.output)
