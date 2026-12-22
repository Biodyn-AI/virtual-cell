"""Laboratory-wise assessment of paired, physically observed earlier and later protein readings."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_protein import safe_mean
from repeat_protein_data import external, sources
from repeat_protein_score import confidence, digest, ordering

ACTIVE = "reliability_ensemble"
CONTRASTS = (
    "generic_cv",
    "atlas_average",
    "anchor_rna",
    "shared_residual",
    "half_atlas",
    "equal_all",
)


def run(stage, root, folder):
    files = [
        "plan.md",
        "source.npz",
        "Shi.npz",
        "NCI60.npz",
        "CRC65.npz",
        "eligible_forecasts.npz",
        "cohort.tsv",
    ]
    forecasts = dict(np.load(folder / "eligible_forecasts.npz"))
    methods = sorted({n.split("__", 1)[1] for n in forecasts})
    if stage == "seal":
        for panel in ("Shi", "NCI60", "CRC65"):
            a = np.load(folder / (panel + ".npz"))
            for k in methods:
                f = forecasts[panel + "__" + k]
                if (
                    f.shape != (sum(~a["cal"]), len(a["target"]))
                    or not np.isfinite(f).all()
                ):
                    raise ValueError(f"{panel} {k} failed")
        (folder / "seal.json").write_text(
            json.dumps({f: digest(folder / f) for f in files}, indent=2) + "\n"
        )
        return
    receipt = json.loads((folder / "seal.json").read_text())
    if not all(digest(folder / f) == v for f, v in receipt.items()):
        raise ValueError("Sealed inputs changed")
    old, prior, dep = sources(root)
    reg = pd.read_csv(folder / "cohort.tsv", sep="\t")
    scores = {}
    losses = {}
    for panel in ("Shi", "NCI60", "CRC65"):
        a = np.load(folder / (panel + ".npz"))
        h = ~a["cal"]
        cell = reg[(reg.panel == panel) & ~reg.cal]
        np.testing.assert_array_equal(a["families"][h], cell.family)
        truth = external(prior, panel, cell.label.to_list(), a["target"].tolist())
        cy = a["calibration"]
        sd = np.maximum(np.sqrt(safe_mean((cy - safe_mean(cy)) ** 2)), 0.1)
        available = np.isfinite(a["CCLE"][h, 64:]) | np.isfinite(a["ProCan"][h, 64:])
        twice = np.isfinite(a["CCLE"][h, 64:]) & np.isfinite(a["ProCan"][h, 64:])
        valid = np.isfinite(cy).sum(0) >= 6
        preds = np.stack([forecasts[panel + "__" + k] for k in methods])
        np.savez_compressed(
            folder / (panel + "_held.npz"),
            truth=truth,
            sd=sd,
            valid=valid,
            available=available,
            both=twice,
            ids=cell.family.to_numpy(str),
        )
        groups = {}
        for st, seen in (
            ("primary", available),
            ("both", twice),
            ("one", available & ~twice),
        ):
            measured = np.isfinite(truth) & valid[None] & seen
            cnt = measured.sum(1)
            donors = cnt > 0
            error = np.where(measured[None], np.abs(preds - truth[None]) / sd, np.nan)
            if not donors.any():
                continue
            loss = np.nansum(error[:, donors], axis=2) / cnt[donors]
            losses.setdefault(st, {})[panel] = loss
            rep = confidence([loss], methods, 41778, ACTIVE, CONTRASTS)
            yy = np.where(measured, truth, np.nan)
            f = preds[methods.index(ACTIVE)]
            rng = np.random.default_rng(8551)
            swaps = (
                [
                    np.nanmean(
                        np.nanmean(
                            abs(f[rng.permutation(len(f))] - yy[donors]) / sd, axis=1
                        )
                    )
                    for _ in range(250)
                ]
                if donors.all()
                else []
            )
            groups[st] = dict(
                donors=int(donors.sum()),
                targets=int(measured.any(0).sum()),
                count=int(measured.sum()),
                rho=ordering(yy, f),
                direct_rho=ordering(yy, preds[methods.index("atlas_average")]),
                swap_cost=float(np.mean(swaps) - rep["mae"][ACTIVE]) if swaps else None,
                **rep,
            )
        scores[panel] = groups
    scores["Frejno_equal_panels"] = {
        st: confidence([d["NCI60"], d["CRC65"]], methods, 41781, ACTIVE, CONTRASTS)
        for st, d in losses.items()
        if {"NCI60", "CRC65"} <= d.keys()
    }
    (folder / "scores.json").write_text(
        json.dumps(
            dict(methods=len(methods), candidate=ACTIVE, sites=scores),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for p, d in scores.items():
        a = d["primary"]
        print(
            p,
            a.get("count"),
            a["rank"],
            a["mae"][ACTIVE],
            a["best"],
            a["gain"],
            a["ci_reselected"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.stage, a.volume, a.folder)
