"""Show how the comparator changes apparent relative gains across endpoint-matched studies."""

import argparse
import gzip
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits


def read(results, name):
    return json.loads(gzip.decompress((results / (name + ".json.gz")).read_bytes()))


def relative_interval(losses, candidate, members):
    ref = losses[candidate]
    bank = np.array([losses[k] for k in members])
    rng = np.random.default_rng(81572)
    counts = rng.multinomial(len(ref), np.ones(len(ref)) / len(ref), size=10000) / len(
        ref
    )
    best = (counts @ bank.T).min(1)
    delta = 100 * (1 - (counts @ ref) / best)
    return 100 * (1 - ref.mean() / bank.mean(1).min()), *np.quantile(
        delta, [0.025, 0.975]
    )


def draw(results):
    broad = read(results, "pancrispr_reserve_scores")["groups"]["primary"]
    av = read(results, "pancrispr_avana_scores")
    ky = read(results, "fresh_organoid_sanger_ky_scores")["native"]
    ret = read(results, "fresh_organoid_sanger_avana_scores")["native"]
    cohorts = [
        (
            "Broad, mixed libraries",
            "17 donors · 12,856 genes",
            broad,
            "symmetric_unrestricted_fitted",
            "by_donor",
        ),
        (
            "Broad, Avana refit",
            "218 donors · 12,562 genes",
            av,
            "library_nested_selected",
            "by_donor",
        ),
        (
            "Sanger, same laboratory",
            "82 donors · 11,336 genes",
            ky,
            "joint_quartiles",
            "donor_mae",
        ),
        (
            "Sanger pilot → Broad",
            "14 paired donors · 11,154 genes",
            ret,
            "joint_quartiles",
            "donor_mae",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.75, bottom=0.20, wspace=0.32)
    color = ["#326a75", "#ac5631"]
    for row, (label, sub, record, candidate, col) in enumerate(cohorts):
        tab = record.get("metrics", record.get("methods"))
        losses = {
            k: np.array(v[col])
            for k, v in tab.items()
            if not k.startswith("symmetric_replayed_project")
        }
        public = [
            k
            for k in losses
            if k.startswith(
                ("local_refit", "symmetric_modern_RF", "refit_published_RF")
            )
        ]
        others = [
            k
            for k in losses
            if k != candidate and not np.array_equal(losses[k], losses[candidate])
        ]
        for j, (ax, peers) in enumerate(zip(axes, [public, others])):
            pt, lo, hi = relative_interval(losses, candidate, peers)
            ax.plot([lo, hi], [row, row], color=color[j], lw=2)
            ax.scatter(pt, row, s=34, color=color[j], zorder=3)
            if j == 0:
                ax.text(
                    -0.06,
                    row - 0.06,
                    label,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10,
                    color="#263640",
                )
                ax.text(
                    -0.06,
                    row + 0.21,
                    sub,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=8,
                    color="#59676d",
                )
    for ax, title in zip(
        axes, ["Best refitted forest", "Best other frozen prediction"]
    ):
        ax.set_title(title, loc="left", pad=16, fontsize=12, fontweight="bold")
        ax.axvline(0, color="#626e75", lw=0.8, ls="--")
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(range(4), [""] * 4)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="#e2e8e8", lw=0.6)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
    fig.text(
        0.63, 0.04, "Reduction in mean absolute error (%)", ha="center", fontsize=10
    )
    path = results / "figures/pancrispr_generalization"
    for ext in ("pdf", "png"):
        fig.savefig(
            path.with_suffix("." + ext), dpi=210, bbox_inches="tight", pad_inches=0.15
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    with threadpool_limits(2):
        draw(args.results)
