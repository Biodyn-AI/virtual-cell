"""Recompute sparse-forecast errors and physical repeat references after joint release."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_6to7_review import acquisition_scores, name_order
from repeat_turnover_controls_review import summarize
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_score import NOMINEE, SITES, verify_release
from repeat_turnover_sparse_source import save_json


def score_section(ids, pred, obs, names, nomination, physical, complexes, draws):
    measured = np.isfinite(obs).any(1)
    report = {"issued": len(ids), "measured": int(measured.sum())}
    if not measured.any():
        return report
    independent = summarize(ids, pred, obs)
    report["all_mae"] = dict(zip(names, independent["scores"]))
    report["physical_repeat"] = independent["repeat"]
    if "models" in report["physical_repeat"]:
        report["physical_repeat"]["models"] = dict(
            zip(names, report["physical_repeat"]["models"])
        )
    report["per_series"] = {}
    for i, series in enumerate(physical):
        visible = np.isfinite(obs[:, i])
        if visible.any():
            report["per_series"][series] = {
                "genes": int(visible.sum()),
                "mae": dict(
                    zip(
                        names,
                        np.mean(
                            abs(pred[visible] - obs[visible, i, None]), axis=0
                        ).tolist(),
                    )
                ),
            }
    if draws and measured.sum() >= 4:
        usable = np.isfinite(obs).any(0)
        review = acquisition_scores(
            ids,
            pred,
            obs[:, usable],
            names,
            nomination,
            np.asarray(physical)[usable].tolist(),
            complexes,
            draws,
        )
        report.update(
            {
                k: review[k]
                for k in ("best", "rank", "gain_vs_best", "independent_intervals")
            }
        )
    return report


def evaluate(root, native, draws):
    verify_release(root)
    complexes = json.loads((native / "complexes.json").read_text())
    out = {"release_sha256": digest(root / "release.json"), "panels": {}}
    for site in SITES:
        for roster, base in (("primary", root), ("expanded", root / "site_specific")):
            key = f"{site}_{roster}"
            with (
                np.load(base / f"{site}_blind.npz") as early,
                np.load(base / f"{site}_truth.npz") as late,
                np.load(root / "models" / (key + "_sealed.npz")) as issued,
            ):
                if not np.array_equal(early["physical"], late["physical"]):
                    raise ValueError("Physical label order differs")
                roles = early["anchor"]
                source = name_order(late["ids"], early["ids"])
                obs = late["late"][source]
                if np.isfinite(obs[roles]).any():
                    raise ValueError(
                        "Sparse held source also contains calibration outcomes"
                    )
                pred_axis = name_order(issued["ids"], early["gene"][~roles])
                names = issued["names"].tolist()
                ids = np.char.upper(early["gene"][~roles])
                pred = issued["values"][pred_axis]
                real = early["physical"] != ""
                if np.isfinite(obs[:, ~real]).any():
                    raise ValueError("Missing physical series contains targets")
                physical = early["physical"][real].tolist()
                obs = obs[~roles][:, real]
                masks = {
                    "all": np.ones(len(ids), bool),
                    "one_pair": early["stratum"][~roles] == "one_pair",
                    "envelope_only": early["stratum"][~roles] == "envelope_only",
                }
                if roster == "expanded":
                    masks["only_additional_site_genes"] = ~early["globally_disjoint"][
                        ~roles
                    ]
            out["panels"][key] = {
                sub: score_section(
                    ids[m], pred[m], obs[m], names, NOMINEE, physical, complexes, draws
                )
                for sub, m in masks.items()
            }
    path = root / "controls/independent_physical_scores.json"
    path.parent.mkdir(exist_ok=True)
    save_json(path, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("native", type=Path)
    cli.add_argument("--draws", type=int, default=16384)
    args = cli.parse_args()
    evaluate(args.root, args.native, args.draws)
