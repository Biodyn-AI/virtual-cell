"""Seal prospective forecasts, then score each independent physical accession and patient family."""

import argparse
import csv
import json
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
from repeat_protein import safe_mean
from repeat_protein_external_confirmation import LABS, NOMINEE
from repeat_protein_external_data import native, ratios, BREAST, COLON
from repeat_protein_score import confidence, digest, ordering
from repeat_protein_transfer import pooled_stack
from repeat_protein_uncertainty import bootstrap


def independent(folder, lab, labels, axis, genes):
    # This implementation uses neither pandas nor xlrd; reproduce the native
    # source values with an independent reader and lookup logic.
    if lab == "Kalocsay":
        accepted = set(axis)
        hits = {}
        repeated = set()
        with (folder / "source" / BREAST).open(encoding="utf-8-sig", newline="") as f:
            records = csv.reader(f)
            header = next(records)
            idx = [
                [
                    i
                    for i, n in enumerate(header)
                    if n == s
                    or re.fullmatch(re.escape(s) + r" \(repeat( [0-9]+)?\)", n)
                ]
                for s in labels
            ]
            for row in records:
                tok = row[0].split("|")
                if len(tok) != 3 or tok[0] != "sp" or tok[1] not in accepted:
                    continue
                k = tok[1]
                if k in hits:
                    repeated.add(k)
                vals = []
                for columns in idx:
                    runs = []
                    for i in columns:
                        try:
                            z = float(row[i])
                        except ValueError:
                            continue
                        if np.isfinite(z):
                            runs.append(z)
                    vals.append(np.median(runs) if runs else np.nan)
                hits[k] = vals
        return np.array(
            [
                hits[k] if k in hits and k not in repeated else [np.nan] * len(labels)
                for k in axis
            ],
            float,
        ).T
    from python_calamine import CalamineWorkbook

    book = CalamineWorkbook.from_path(str(folder / "source" / COLON))
    rows = iter(book.get_sheet_by_name("Table 2").to_python())
    header = next(rows)
    columns = [header.index(k) for k in labels]
    accepted = set(genes)
    found = {}
    duplicated = set()
    for r in rows:
        k = r[0]
        if k not in accepted:
            continue
        if k in found:
            duplicated.add(k)
        found[k] = [r[i] if isinstance(r[i], (float, int)) else np.nan for i in columns]
    return np.array(
        [
            found[k] if k in found and k not in duplicated else [np.nan] * len(labels)
            for k in genes
        ],
        float,
    ).T


def work(stage, folder):
    roster = pd.read_csv(folder / "cohort.tsv", sep="\t")
    dev = pd.read_csv(folder / "development.tsv", sep="\t")
    src = dict(np.load(folder / "source.npz"))
    forecasts = dict(np.load(folder / "forecasts.npz"))
    methods = sorted({n.split("__", 1)[1] for n in forecasts})
    if (
        roster.family.duplicated().any()
        or set(roster.family) & (set(dev.family) | set(src["families"]))
        or set(dev.family) & set(src["families"])
    ):
        raise ValueError("Patient family conflict")
    files = [
        "plan.md",
        "provenance.md",
        "forecast_code.py",
        "roster.json",
        "cohort.tsv",
        "development.tsv",
        "source.npz",
        "forecasts.npz",
        *[k + ".npz" for k in LABS],
        *[x.name for x in folder.glob("dev_*.npz")],
    ]
    if stage == "seal":
        for lab in LABS:
            a = np.load(folder / (lab + ".npz"))
            h = ~a["cal"]
            np.testing.assert_array_equal(src["target"], a["target"])
            for k in methods:
                f = forecasts[lab + "__" + k]
                if f.shape != (sum(h), len(a["target"])) or not np.isfinite(f).all():
                    raise ValueError((lab, k))
        (folder / "seal.json").write_text(
            json.dumps({f: digest(folder / f) for f in files}, indent=2) + "\n"
        )
        return
    receipt = json.loads((folder / "seal.json").read_text())
    if not all(digest(folder / f) == v for f, v in receipt.items()):
        raise ValueError("Sealed inputs changed")
    scores = {}
    checks = {}
    metadata = json.loads((folder / "roster.json").read_text())
    for site in LABS:
        q = dict(np.load(folder / (site + ".npz")))
        case = roster[(roster.panel == site) & ~roster.cal]
        axis = q["target"].tolist()
        genes = q["genes"].tolist()
        ids = case.label.tolist()
        c = q["cal"]
        h = ~c
        np.testing.assert_array_equal(case.family, q["families"][h])
        raw = native(folder, site, ids, axis, genes)
        orig = independent(folder, site, ids, axis, genes)
        np.testing.assert_allclose(raw, orig, rtol=0, atol=1e-8, equal_nan=True)
        mode = metadata["labs"][site]["transform"]
        truth = ratios(raw, mode)
        cy = q["y"]
        sd = np.maximum(np.sqrt(safe_mean((cy - safe_mean(cy)) ** 2)), 0.2)
        avail = np.isfinite(q["CCLE"][h]) | np.isfinite(q["ProCan"][h])
        valid = np.isfinite(truth) & avail & (np.isfinite(cy).sum(0) >= 4)
        counts = valid.sum(1)
        if np.any(counts == 0):
            raise ValueError("Entire patient missing")
        pred = np.stack([forecasts[site + "__" + n] for n in methods])
        idx = methods.index(NOMINEE)
        errors = np.where(valid[None], abs(pred - truth) / sd, np.nan)
        loss = np.nanmean(errors, axis=2)
        contrast = (
            "cis",
            "direct_affine",
            "direct_stack_pooled",
            "residual_stack_pooled",
            "direct_huber_0.25_4",
            "global_calibration_mixture",
            "historical_only_mixture",
        )
        rep = confidence([loss], methods, 29564, NOMINEE, contrast)
        obs = np.where(valid, truth, np.nan)
        rank = ordering(obs, pred[idx])
        strong = rep["best"]
        # The reported observed-count error conditions on positive count labels.
        # Missingness is a different endpoint and is not imputed into the metric.
        group = dict(
            donors=len(ids),
            targets=int(valid.any(0).sum()),
            count=int(valid.sum()),
            raw_zero=int((raw == 0).sum()),
            raw_missing=int((~np.isfinite(raw)).sum()),
            candidate_rankcor=rank,
            cis_rankcor=ordering(obs, pred[methods.index("cis")]),
            winner_rankcor=ordering(obs, pred[methods.index(strong)]),
            **rep,
        )
        only_procan = valid & np.isfinite(q["ProCan"][h]) & ~np.isfinite(q["CCLE"][h])
        support = only_procan.any(1)
        if support.any():
            subloss = np.nanmean(
                np.where(only_procan[None], errors, np.nan)[:, support], axis=2
            )
            group["previous_procan_only"] = dict(
                donors=int(support.sum()),
                count=int(only_procan.sum()),
                **confidence([subloss], methods, 65618, NOMINEE, contrast),
            )
        scores[site] = group
        np.savez_compressed(
            folder / (site + "_held.npz"),
            truth=truth,
            sd=sd,
            mask=valid,
            families=q["families"][h],
        )
        own = pooled_stack(src, q)
        np.testing.assert_allclose(
            own, pred[methods.index("direct_stack_pooled")], rtol=3e-6, atol=2e-5
        )
        s2 = np.maximum(np.nanstd(cy.astype(float), axis=0), 0.2)
        err = np.abs(pred - ratios(orig, mode)) / s2
        alternate = np.stack(
            [[r[m].mean() for r, m in zip(xx, valid)] for xx in err]
        ).mean(1)
        np.testing.assert_allclose(alternate, loss.mean(1), atol=1e-6)
        actual = methods[int(np.argmin(loss.mean(1)))]
        j = methods.index(actual)
        order = np.argsort(loss.mean(1))
        distinct = []
        for i in order:
            if not any(
                np.allclose(loss[i], loss[a], rtol=0, atol=1e-7) for a in distinct
            ):
                distinct.append(i)
        if j not in distinct:
            j = distinct[0]
            actual = methods[j]
        ci = confidence(
            [loss[distinct]], [methods[a] for a in distinct], 67713, actual, ()
        )
        checks[site] = dict(
            independent_reader_max_error=float(np.nanmax(abs(raw - orig))),
            max_mae_delta=float(abs(alternate - loss.mean(1)).max()),
            pooled_deployment_max_abs_delta=float(
                abs(own - pred[methods.index("direct_stack_pooled")]).max()
            ),
            actual_winner=actual,
            runner=ci["best"],
            gain=ci["gain"],
            ci_reselected=ci["ci_reselected"],
            unique_vectors=len(distinct),
        )
    intervals = bootstrap(folder, "external", LABS, NOMINEE)
    for site, g in scores.items():
        g["two_way_reselected"] = intervals[site][
            "competitor_reselection_donor_protein_ci"
        ]
        print(
            site,
            g["count"],
            g["mae"][NOMINEE],
            g["rank"],
            g["best"],
            g["gain"],
            g["ci_reselected"],
            g["two_way_reselected"],
        )
    for name, obj in (
        ("scores", dict(candidate=NOMINEE, methods=len(methods), sites=scores)),
        ("verification", checks),
        ("method_intervals", intervals),
    ):
        (folder / (name + ".json")).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        work(a.stage, a.folder)
