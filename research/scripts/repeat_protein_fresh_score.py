"""Protect prospective model freezes and compare new laboratories on matched donor–accession pairs."""

import argparse
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from repeat_protein_fresh import NOMINEE
from repeat_protein_fresh_data import LABS, native
from repeat_protein import safe_mean
from repeat_protein_score import confidence, digest, ordering


def score(stage, folder, nominee=NOMINEE):
    files = [
        "plan.md",
        "cohort.tsv",
        "development.tsv",
        "forecast_code.py",
        "source.npz",
        "forecasts.npz",
        *[x + ".npz" for x in LABS],
        *[x.name for x in folder.glob("dev_*.npz")],
        *[x.name for x in folder.glob("original_*.npz")],
    ]
    bank = dict(np.load(folder / "forecasts.npz"))
    methods = sorted({n.split("__", 1)[1] for n in bank})
    roster = pd.read_csv(folder / "cohort.tsv", sep="\t")
    dev = pd.read_csv(folder / "development.tsv", sep="\t")
    source = set(np.load(folder / "source.npz")["families"])
    if (
        roster.family.duplicated().any()
        or set(roster.family) & (source | set(dev.family))
        or source & set(dev.family)
    ):
        raise ValueError("Patient family cross-contamination")
    if stage == "seal":
        for lab in LABS:
            a = np.load(folder / (lab + ".npz"))
            for k in methods:
                f = bank[lab + "__" + k]
                if (
                    f.shape != (sum(~a["cal"]), len(a["target"]))
                    or not np.isfinite(f).all()
                ):
                    raise ValueError((lab, k))
        (folder / "seal.json").write_text(
            json.dumps({s: digest(folder / s) for s in files}, indent=2) + "\n"
        )
        return
    receipt = json.loads((folder / "seal.json").read_text())
    if not all(digest(folder / f) == v for f, v in receipt.items()):
        raise ValueError("Sealed inputs changed")
    scores = {}
    for lab in LABS:
        a = np.load(folder / (lab + ".npz"))
        h = ~a["cal"]
        cell = roster[(roster.panel == lab) & ~roster.cal]
        np.testing.assert_array_equal(a["families"][h], cell.family)
        runs = native(folder, lab, cell.label.tolist(), a["target"].tolist())
        truth = np.nanmedian(runs, axis=1)
        cy = a["y"]
        sd = np.maximum(np.sqrt(safe_mean((cy - safe_mean(cy)) ** 2)), 0.2)
        avail = np.isfinite(a["CCLE"]) | np.isfinite(a["ProCan"])
        primary = np.isfinite(truth) & avail[h] & (np.isfinite(cy).sum(0) >= 4)
        counts = primary.sum(1)
        if np.any(counts == 0):
            raise ValueError("An entire held donor lacks outcomes")
        preds = np.stack([bank[lab + "__" + k] for k in methods])
        idx = methods.index(nominee)
        errors = np.where(primary, abs(preds - truth[None]) / sd, 0)
        loss = errors.sum(2) / counts
        info = confidence(
            [loss],
            methods,
            70741,
            nominee,
            (
                "cis",
                "direct_affine",
                "generic_empirical_12",
                "residual_stack_pooled",
                "conditional_prior",
                "direct_stack_pooled",
            ),
        )
        # Resample both entire donors and accession columns. Preserve the same
        # resampled observations and per-donor denominator for both forecasts.
        rng = np.random.default_rng(9981)
        ci = {}
        for k in sorted(
            {
                info["best"],
                "cis",
                "direct_affine",
                "generic_empirical_12",
                "direct_stack_pooled",
            }
        ):
            delta = errors[methods.index(k)] - errors[idx]
            bootstrap = []
            for _ in range(1200):
                rows = rng.integers(len(truth), size=len(truth))
                cols = rng.integers(len(sd), size=len(sd))
                numer = delta[:, cols].sum(1)
                den = primary[:, cols].sum(1)
                bootstrap.append(np.mean((numer[rows] / np.maximum(den[rows], 1))))
            ci[k] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
        pairs = primary & np.isfinite(runs).all(1)
        rep = np.where(pairs, abs(runs[:, 0] - runs[:, 1]) / sd, np.nan)
        scores[lab] = dict(
            donors=len(truth),
            targets=int(primary.any(0).sum()),
            count=int(primary.sum()),
            raw_RNA_rank=ordering(
                np.where(primary, truth, np.nan), preds[methods.index("cis")]
            ),
            model_rankcor=ordering(np.where(primary, truth, np.nan), preds[idx]),
            two_way=ci,
            replicates_both=int(pairs.sum()),
            replicate_difference=float(np.nanmean(np.nanmean(rep, 1))),
            **info,
        )
        np.savez_compressed(
            folder / (lab + "_held.npz"),
            runs=runs,
            truth=truth,
            sd=sd,
            mask=primary,
            families=a["families"][h],
        )
    out = dict(candidate=nominee, methods=len(methods), sites=scores)
    (folder / "scores.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for k, i in scores.items():
        print(
            k,
            i["count"],
            i["mae"][nominee],
            i["rank"],
            i["best"],
            i["gain"],
            i["ci_reselected"],
            i["two_way"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--robust", action="store_true")
    a = p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from repeat_protein_robust import NOMINEE as ROBUST_NOMINEE

        score(a.stage, a.folder, ROBUST_NOMINEE if a.robust else NOMINEE)
