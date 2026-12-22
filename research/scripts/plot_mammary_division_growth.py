"""Plot measured division activity and the separate zinc-resupply count benchmark."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parents[1]/"results"
    with gzip.open(folder/"sister_clock_growth.json.gz") as handle:
        growth = json.load(handle)
    with gzip.open(folder/"fate_transfer_resupply_scores.json.gz") as handle:
        switch = json.load(handle)["outcomes"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.1, 4.3), layout="constrained")
    for axis in (left, right):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#dfdfdf", linewidth=.8)
        axis.set_axisbelow(True)

    days = np.arange(1, 5)
    for well, measurements in growth["fields"].items():
        left.plot(days, [r["rate"] for r in measurements], color="#b7b7b7", alpha=.8, lw=1.1)
    left.plot(days, [r["rate"] for r in growth["pooled_days"]], "o-", color="#076a65", lw=3)
    left.set(title="Confirmed divisions in seven wells", xlabel="Day of imaging",
             ylabel="Divisions per 100 tracked cell-hours", xticks=days, ylim=(0, None))
    left.text(.02, .04, "Gray lines show individual wells\nGreen line pools tracked cell-hours",
              transform=left.transAxes, fontsize=9)

    times = (30, 36, 48, 59)
    colors = ("#555555", "#086e69", "#b75b24")
    names = (("instant", "Immediate restart"), ("S_G2_M_delay", "16.29-hour delay"),
             ("full_cycle_delay", "20.33-hour delay"))
    for (model, label), color in zip(names, colors):
        errors = [np.mean([switch[f"{arm}/{t}"]["log2_mae"][model] for arm in ("MM","ZR")]) for t in times]
        right.plot(times, errors, "o-", label=label, color=color, linewidth=2)
    right.set(title="Count forecasts after zinc resupply", xlabel="Hours since withdrawal (resupply at 24 h)",
              ylabel="Mean absolute log₂ count error", xticks=times, ylim=(0, None))
    right.legend(frameon=False, loc="upper left", fontsize=9)
    for axis in (left, right):
        axis.title.set_fontweight("bold")
        axis.title.set_fontsize(12)
    figure.savefig(folder/"mammary_division_growth.png", dpi=180)


if __name__ == "__main__":
    main()
