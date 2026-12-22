"""Seal predictions, then evaluate held donor families on previously unscored proteins."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from repeat_protein_data import external, sources
from repeat_protein import safe_mean

NOMINEE = "assembly_ensemble"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(folder):
    files = [
        "plan.md",
        "model_spec.md",
        "cohort.tsv",
        "CCLE.npz",
        "ProCan.npz",
        "Shi.npz",
        "NCI60.npz",
        "CRC65.npz",
        "forecasts.npz",
        "mofa.npz",
    ]
    # Every lab needs every method before a held target is attached.
    with np.load(folder / "forecasts.npz") as f, np.load(folder / "mofa.npz") as m:
        names = sorted({k.split("__", 1)[1] for k in [*f.files, *m.files]})
        for panel in ("Shi", "NCI60", "CRC65"):
            with np.load(folder / (panel + ".npz")) as case:
                expected = (int((~case["cal"]).sum()), len(case["targets"]))
            for name in names:
                k = panel + "__" + name
                actual = (f if k in f.files else m)[k]
                if actual.shape != expected or not np.isfinite(actual).all():
                    raise ValueError(f"Bad forecasts: {k}")
    receipt = dict(methods=names, sha256={p: digest(folder / p) for p in files})
    (folder / "seal.json").write_text(json.dumps(receipt, indent=2) + "\n")


def confidence(
    losses,
    names,
    seed,
    nominee=NOMINEE,
    contrasts=(
        "generic_ensemble",
        "shuffled_ensemble",
        "cis_rna",
        "partner_direct",
        "equal_all",
    ),
):
    # Each panel has its own measurement scale and disjoint receiving families.
    rng = np.random.default_rng(seed)
    point = np.mean([v.mean(1) for v in losses], axis=0)
    bootstrap = np.mean(
        [
            v[:, rng.integers(v.shape[1], size=(6000, v.shape[1]))].mean(2)
            for v in losses
        ],
        axis=0,
    )
    active = names.index(nominee)
    other = np.flatnonzero(np.arange(len(names)) != active)
    best = int(other[np.argmin(point[other])])
    ci = lambda diff: np.quantile(diff, [0.025, 0.975]).tolist()
    a = point[best] - point[active]
    return dict(
        mae=dict(zip(names, point.tolist())),
        best=names[best],
        rank=int(1 + (point < point[active]).sum()),
        gain=float(a),
        percent=float(100 * a / point[best]),
        ci_reselected=ci(bootstrap[other].min(0) - bootstrap[active]),
        fixed={
            k: dict(
                gain=float(point[names.index(k)] - point[active]),
                ci=ci(bootstrap[names.index(k)] - bootstrap[active]),
            )
            for k in sorted({names[best], *contrasts})
        },
    )


def ordering(truth, pred):
    numbers = []
    for y, p in zip(truth.T, pred.T):
        ok = np.isfinite(y)
        if ok.sum() >= 6 and np.ptp(y[ok]) > 0:
            numbers.append(
                float(np.corrcoef(rankdata(y[ok]), rankdata(p[ok]))[0, 1])
                if np.ptp(p[ok]) > 0
                else 0.0
            )
    return float(np.mean(numbers))


def score(volume, folder):
    sealed = json.loads((folder / "seal.json").read_text())
    for name, value in sealed["sha256"].items():
        if digest(folder / name) != value:
            raise ValueError(f"Inputs changed: {name}")
    registry = pd.read_csv(folder / "cohort.tsv", sep="\t")
    names = sealed["methods"]
    bank = {
        **dict(np.load(folder / "forecasts.npz")),
        **dict(np.load(folder / "mofa.npz")),
    }
    _, prior, _ = sources(volume)
    strata = ("physical_partners", "all", "unlinked")
    scores = {}
    losses = {k: {} for k in strata}
    cohort = {}
    for panel in ("Shi", "NCI60", "CRC65"):
        a = dict(np.load(folder / (panel + ".npz")))
        case = registry[(registry.panel == panel) & ~registry.cal]
        np.testing.assert_array_equal(case.family, a["family"][~a["cal"]])
        truth = external(prior, panel, case.label.to_list(), a["targets"].tolist())
        scale = np.maximum(np.sqrt(safe_mean((a["y"] - safe_mean(a["y"])) ** 2)), 0.1)
        np.savez_compressed(
            folder / (panel + "_held.npz"),
            truth=truth,
            scale=scale,
            targets=a["targets"],
            families=case.family.to_numpy(str),
        )
        enough = np.isfinite(a["y"]).sum(0) >= 6
        site = panel + "__"
        pred = np.array([bank[site + k] for k in names])
        if set(case.family) & set(np.load(folder / "ProCan.npz")["family"]):
            raise ValueError("Family leak")
        group = {}
        for st, mask in zip(
            strata, [a["links"].any(0), np.ones(len(scale), bool), ~a["links"].any(0)]
        ):
            use = mask & enough
            norm = abs(pred[:, :, use] - truth[None, :, use]) / scale[None, None, use]
            ok = np.isfinite(truth[:, use]).any(axis=1)
            loss = np.nanmean(norm[:, ok, :], axis=2)
            losses[st][panel] = loss
            rep = confidence([loss], names, 6619)
            # Mismatched receiving signatures retain intercepts, target list and scale.
            rng = np.random.default_rng(413)
            candidate = pred[names.index(NOMINEE)][:, use]
            center = rep["mae"][NOMINEE]
            swaps = [
                np.nanmean(
                    np.nanmean(
                        abs(candidate[rng.permutation(len(candidate))] - truth[:, use])
                        / scale[use],
                        axis=1,
                    )
                )
                for _ in range(499)
            ]
            group[st] = dict(
                donors=int(ok.sum()),
                n_targets=int(use.sum()),
                observations=int(np.isfinite(truth[:, use]).sum()),
                rho=ordering(truth[:, use], candidate),
                swap_cost=float(np.mean(swaps) - center),
                **rep,
            )
        scores[panel] = group
        cohort[panel] = dict(held=len(case), calibration=int(a["cal"].sum()))
    scores["Frejno_equal_panels"] = {
        st: confidence([losses[st]["CRC65"], losses[st]["NCI60"]], names, 6623)
        for st in strata
    }
    out = dict(nominated=NOMINEE, methods=len(names), cohorts=cohort, sites=scores)
    (folder / "scores.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for p, s in scores.items():
        g = s["physical_partners"]
        print(
            p,
            g.get("n_targets"),
            g.get("observations"),
            g["rank"],
            g["mae"][NOMINEE],
            g["best"],
            g["gain"],
            g["ci_reselected"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.folder)
    else:
        score(a.volume, a.folder)
