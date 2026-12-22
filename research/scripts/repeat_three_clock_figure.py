"""Render date-specific forecast errors and measured growth after the three-clock trials close."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from repeat_three_clock_release import NOMINEE


def figure(stage, destination):
    report = json.loads((stage / "scores.json").read_text())["comparison"]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 6.6),
        layout="constrained",
        gridspec_kw={"height_ratios": [1, 1.3]},
    )
    for j, (site, lab, display) in enumerate(
        (
            ("berlin", "berlin", "Berlin · original well measurements"),
            ("munich", "munich_DMSO", "Munich · published image reader"),
        )
    ):
        s = report[lab]["log2"]["all_distinct_recipes"]
        dates = s["dates"]
        best = s["best_rival"]
        up = axes[0, j]
        positions = np.arange(len(dates))
        actual = np.array([s["by_method"][NOMINEE]["per_date"][d] for d in dates])
        rival = np.array([s["by_method"][best]["per_date"][d] for d in dates])
        up.hlines(
            positions,
            np.minimum(actual, rival),
            np.maximum(actual, rival),
            color="#b7c0c5",
            linewidth=2,
        )
        up.scatter(
            actual,
            positions,
            marker="o",
            s=40,
            c="#00695c",
            zorder=3,
            label="Nominated kinetics",
        )
        up.scatter(
            rival,
            positions,
            marker="D",
            s=32,
            c="#914b17",
            zorder=3,
            label="Best different recipe",
        )
        up.set_yticks(positions, [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in dates])
        up.invert_yaxis()
        up.set(xlabel="Mean absolute log₂ growth error", title=display, xlim=(0, None))
        up.grid(axis="x", alpha=0.18)
        if j == 0:
            up.legend(loc="best", fontsize=8)
        q = pd.read_csv(stage / "receiving" / (site + ".csv"), dtype={"date": str})
        truth = pd.read_csv(stage / "receiving" / (site + "_held.csv"))
        q = q.merge(
            truth[["group_id", "count36"]], on="group_id", validate="one_to_one"
        )
        with np.load(stage / (site + "_forecasts.npz")) as bank:
            q = q.set_index("group_id").loc[bank["ids"].tolist()].reset_index()
            mask = q.count36.notna()
            if site == "munich":
                mask &= q.role.eq("DMSO")
            measured = np.log2(
                (q.loc[mask, "count36"] + 1) / (q.loc[mask, "count24"] + 1)
            ).to_numpy()
            estimated = bank["values"][bank["names"].tolist().index(NOMINEE), mask]
        low, high = min(np.min(measured), np.min(estimated)), max(
            np.max(measured), np.max(estimated)
        )
        span = max(0.1, high - low)
        lim = (low - 0.04 * span, high + 0.04 * span)
        down = axes[1, j]
        down.plot(lim, lim, color="#77838b", alpha=0.65, linewidth=1, zorder=1)
        down.scatter(
            measured,
            estimated,
            alpha=0.49,
            s=13,
            color="#00695c",
            edgecolor="none",
            zorder=2,
        )
        down.set(
            xlim=lim,
            ylim=lim,
            aspect="equal",
            xlabel="Measured 24–36 h log₂ change",
            ylabel="Predicted 24–36 h log₂ change",
        )
        down.axhline(0, color="#777", linewidth=0.4)
        down.axvline(0, color="#777", linewidth=0.4)
        for ax in (up, down):
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Forecasting the next 12 hours from three nuclear counts",
        fontsize=15,
        fontweight="semibold",
    )
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("destination", type=Path)
    p = cli.parse_args()
    figure(p.stage, p.destination)
