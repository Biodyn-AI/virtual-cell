"""Show the paired cost of removing each input family before and after the untouched test."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(results):
    old = json.loads((results / "pancrispr_source_ablation_scores.json").read_text())[
        "comparisons"
    ]
    new = json.loads(
        gzip.decompress((results / "pancrispr_reserve_scores.json.gz").read_bytes())
    )["groups"]["primary"]
    families = [
        ("project", "Historical mixture"),
        ("public", "Original forests"),
        ("modern", "Retrained forests"),
        ("local", "Local references"),
    ]
    cohort = ["landmark", "second", "reserve"]
    measures = {}
    for c in cohort:
        if c != "reserve":
            part = old["2026-12-05-pancrispr-" + c]
            measures[c] = [
                (
                    part["without_" + f + "_fitted"]["point"],
                    *part["without_" + f + "_fitted"]["interval"],
                )
                for f, _ in families
            ]
        else:
            p = np.array(new["metrics"]["symmetric_unrestricted_fitted"]["by_donor"])
            draws = np.random.default_rng(81572).integers(0, len(p), (10000, len(p)))
            measures[c] = []
            for fam, _ in families:
                delta = (
                    np.array(
                        new["metrics"]["symmetric_without_" + fam + "_fitted"][
                            "by_donor"
                        ]
                    )
                    - p
                )
                measures[c].append(
                    (delta.mean(), *np.quantile(delta[draws].mean(1), [0.025, 0.975]))
                )
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.55), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.24, top=0.75, wspace=0.16)
    for i, (ax, key) in enumerate(zip(axes, cohort)):
        color = ["#536d80", "#536d80", "#08786d"][i]
        ax.axvline(0, color="#687984", lw=0.8, ls="--")
        for j, (center, lower, upper) in enumerate(measures[key]):
            ax.plot(
                1000 * np.array([lower, upper]), [j, j], lw=1.6, color=color, zorder=2
            )
            ax.scatter(1000 * center, j, s=34, color=color, zorder=3)
        ax.set_yticks(range(4), [label for _, label in families])
        ax.set_ylim(3.55, -0.55)
        ax.grid(axis="y", color="#e4e9e9", lw=0.6)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set_title(
            ["57 donors", "14 donors", str(new["patients"]) + " donors"][i],
            loc="left",
            size=13,
            pad=20,
            fontweight="bold",
            color=color,
        )
        ax.text(
            0,
            1.055,
            "Untouched validation" if key == "reserve" else "Post hoc comparison",
            transform=ax.transAxes,
            color=color,
            fontsize=9,
        )
    fig.text(
        0.56,
        0.04,
        "Increase in mean absolute error after removal (in thousandths of a gene-effect unit)",
        ha="center",
        fontsize=10,
    )
    path = results / "figures/pancrispr_source_contributions"
    for suffix in ["png", "pdf"]:
        fig.savefig(
            path.with_suffix("." + suffix),
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.18,
        )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    draw(parser.parse_args().results)
