"""Score the fixed measurement-aware nominee against its exact matched ablations and prior field."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_treated_control import STUDIES, summarize
from repeat_turnover_treated_mixture import NOMINEE


def review(folder):
    report = {}
    for site in STUDIES:
        with (
            np.load(folder / f"{site}_calibration.npz") as z,
            np.load(folder / f"{site}_oof.npz") as old,
            np.load(folder / f"{site}_mixture.npz") as new,
        ):
            if not np.array_equal(old["ids"], new["ids"]) or not np.array_equal(
                old["fold"], new["fold"]
            ):
                raise ValueError("Different calibration genes or folds")
            bank = {
                "ids": old["ids"],
                "names": np.r_[old["names"], new["names"]],
                "values": np.c_[old["values"], new["values"]],
            }
            names = bank["names"].tolist()
            i = names.index(NOMINEE)
            err = np.abs(bank["values"] - z["treated24"][:, None])
            item = summarize(z, bank, NOMINEE)
            rng = np.random.default_rng(20261257)
            groups = {
                "previous_23": np.arange(len(old["names"])),
                "same_two_component_zero": np.array([names.index("zero/k2/median")]),
                "same_two_component_pooled": np.array(
                    [names.index("pooled/k2/median")]
                ),
                "early_or_late_ridge_ablations": np.array(
                    [j for j, n in enumerate(names) if n.startswith("ridge/")]
                ),
            }
            draws = {k: [] for k in groups}
            n = len(err)
            for _ in range(64):
                w = rng.multinomial(n, np.full(n, 1 / n), size=128)
                mae = w @ err / n
                for k, idx in groups.items():
                    draws[k].extend(mae[:, idx].min(1) - mae[:, i])
            avg = err.mean(0)
            item["same_input_comparisons"] = {
                k: {
                    "gain": float(avg[idx].min() - avg[i]),
                    "paired_ci95": np.quantile(draws[k], [0.025, 0.975]).tolist(),
                }
                for k, idx in groups.items()
            }
            report[site] = item
    (folder / "mixture_results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    review(cli.parse_args().folder)
