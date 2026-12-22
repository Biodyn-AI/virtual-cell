"""Describe the standard foundation regressor on every fresh study and competitor budget."""

import argparse
from pathlib import Path

import numpy as np
from repeat_drug_data import write_json
from repeat_drug_tabicl_data import PANELS
from repeat_drug_tabicl_score import assess


def review(root):
    out = root / "tabicl"
    extra = out / "boosting"
    pieces = {}
    summary = {}
    for panel in PANELS:
        with (
            np.load(out / panel / "scored_truth.npz") as ground,
            np.load(extra / (panel + ".npz")) as trees,
        ):
            for site in np.unique(ground["site"]):
                use = ~ground["historical"] & (ground["site"] == site)
                pieces.setdefault(site, []).append(
                    (
                        trees["values"][:, use],
                        ground["actual"][use],
                        ground["family"][use],
                        ground["drug"][use],
                    )
                )
            boosted = trees["names"].tolist()
    with (
        np.load(out / "transfer/forecasts.npz") as main,
        np.load(extra / "calibrated.npz") as lifted,
    ):
        for site, parts in pieces.items():
            trees = np.concatenate([p[0] for p in parts], axis=1)
            y, f, d = [np.concatenate([p[i] for p in parts]) for i in [1, 2, 3]]
            m = main["site"] == site
            if not all(
                np.array_equal(z[k][m], v)
                for z in [main, lifted]
                for k, v in [("family", f), ("drug", d)]
            ):
                raise ValueError("Held input order mismatch")
            strict = main["strictly_new"][m]
            sets = [
                (
                    "original_budget",
                    main["names"][:55].tolist() + boosted,
                    np.r_[main["values"][:55, m], trees],
                ),
                (
                    "extra_calibration",
                    main["names"].tolist() + boosted + lifted["names"].tolist(),
                    np.r_[main["values"][:, m], trees, lifted["values"][:, m]],
                ),
            ]
            for label, names, forecasts in sets:
                target = "tabicl_direct_median"
                for cohort, mask in [
                    ("new", np.ones(len(y), bool)),
                    ("strict", strict),
                ]:
                    result = assess(
                        names,
                        forecasts[:, mask],
                        y[mask],
                        f[mask],
                        d[mask],
                        candidate=target,
                        original_names=names[:48],
                    )
                    ranks = sorted(names, key=lambda n: result["mae"][n])
                    summary.setdefault(site, {}).setdefault(label, {})[cohort] = {
                        "rank": 1
                        + sum(result["mae"][k] < result["mae"][target] for k in names),
                        "tied_names": [
                            k
                            for k in names
                            if result["mae"][k] == result["mae"][target]
                        ],
                        "of": len(names),
                        "mae": result["mae"][target],
                        "curves": result["scored"],
                        "donors": result["families"],
                        "compounds": result["compounds"],
                        "against_all_rivals": result["expanded"],
                        "against_prior_48": result["original"],
                        "best_three": {n: result["mae"][n] for n in ranks[:3]},
                    }
    write_json(out / "direct_review.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    review(p.parse_args().root)
