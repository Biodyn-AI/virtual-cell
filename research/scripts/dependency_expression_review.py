"""Score sealed expression/fitness predictions on original CTRPv2 curves."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from dependency_expression_data import assay_sources, raw_held, treatment_map
from superiority_dependency_bridge_study import digest, folders
from superiority_drug_review import compare


def overlap_chemistry(root, out):
    ref = root / "analyses/2026-12-06-superiority-dependency"
    _, source, _ = folders(root)
    _, mapping = assay_sources(root)
    tab = pd.read_csv(mapping, dtype=str, keep_default_na=False)
    lookup = treatment_map(tab)
    chem = set(np.load(out / "inputs.npz")["chemistry"])
    overlaps = {}
    for assay in ["gdsc2", "prism"]:
        drugs = set(np.load(ref / (assay + "_inputs.npz"))["drugs"])
        selected = set()
        if assay == "gdsc2":
            for row in tab.itertuples():
                if drugs.intersection(row.gdsc_drugid.split(";")):
                    selected.add(row.inchikey[:14])
        else:
            ann = pd.read_csv(
                source / "primary-screen-replicate-collapsed-treatment-info.csv"
            )
            # Treatment rows include the Broad ID and the original salts' SMILES.
            keys = set(
                ann.loc[ann.column_name.isin(drugs), "broad_id"].dropna().str[:13]
            )
            for row in tab.itertuples():
                if any(str(i)[:13] in keys for i in row.ctrp2_broad_cpd_id.split(";")):
                    for j in row.ctrp2_master_cpd_id.split(";"):
                        if j.isdigit() and int(j) in lookup:
                            selected.add(lookup[int(j)])
        overlaps[assay] = int(len(chem & selected))
    return overlaps


def report(root, out):
    seals = json.loads((out / "forecast_seal.json").read_text())
    for name, expected in seals.items():
        if digest(out / name) != expected:
            raise ValueError("Forecast or inputs changed after seal")
    y, tolerance = raw_held(root, out)
    with (
        np.load(out / "forecasts.npz") as predictions,
        np.load(out / "inputs.npz") as features,
    ):
        m = ~features["training"]
        for k in ["ids", "drugs", "patients", "tissue", "bucket"]:
            np.testing.assert_array_equal(
                predictions[k], features[k] if k == "drugs" else features[k][m]
            )
        ids = predictions["ids"]
        drugs = predictions["drugs"]
        names = list(predictions["names"])
        bank = dict(zip(names, predictions["forecasts"]))
        b = features["bucket"][m]
        t = features["tissue"][m]
    np.savez_compressed(out / "held.npz", ids=ids, drugs=drugs, observed=y)
    whole = {}
    for name, mask in [("a", b == 8), ("b", b == 9), ("pooled", b >= 8)]:
        observed = mask & np.isfinite(y).any(axis=1)
        yy = y[observed]
        sub = {k: v[observed] for k, v in bank.items()}
        candidate = "coupled_expression"
        r = compare(sub, yy, t[observed], candidate)
        losses = {k: np.nanmean(abs(v - yy), 1) for k, v in sub.items()}
        rng = np.random.default_rng(625)
        draws = rng.integers(len(yy), size=(5000, len(yy)))
        r["paired_contrasts"] = {}
        for k in [
            "sham_coupled",
            "global",
            "no_target_rna_coupled",
            "prior_coupled",
            "global_equal",
            "fixed_equal_named",
        ]:
            delta = losses[k] - losses[candidate]
            r["paired_contrasts"][k] = {
                "gain": float(delta.mean()),
                "ci95": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
            }
        # Where two standalone RNA and fitness methods differ, inform interpretation of the model changes.
        r["rank_by_method"] = {}
        for k in [candidate, "sham_coupled", "prior_coupled", "global", r["best"]]:
            ranks = []
            for a, p in zip(yy.T, sub[k].T):
                ok = np.isfinite(a)
                if ok.sum() >= 8 and np.ptp(a[ok]) > 0:
                    ranks.append(
                        spearmanr(a[ok], p[ok]).statistic if np.ptp(p[ok]) > 0 else 0
                    )
            r["rank_by_method"][k] = float(np.mean(ranks))
        whole[name] = r
        print(
            name,
            r["donors"],
            r["measurements"],
            r["candidate_mae"],
            r["best"],
            r["best_mae"],
            r["ci95"],
            flush=True,
        )
    truth_rcpt = {
        "raw_independent_max_abs": tolerance,
        "eligible_compounds": y.shape[1],
        "previous_compound_overlap": overlap_chemistry(root, out),
    }
    receipt = dict(
        source_check=truth_rcpt,
        cohort=json.loads((out / "cohort.json").read_text()),
        frozen_sha256=seals,
        arms=whole,
    )
    (out / "scores.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["seal", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.action == "seal":
        files = [
            "inputs.npz",
            "forecasts.npz",
            "frozen_plan.md",
            "cohort.json",
            "drug_annotations.tsv",
            "roster.tsv",
        ]
        (a.out / "forecast_seal.json").write_text(
            json.dumps({f: digest(a.out / f) for f in files}, indent=2) + "\n"
        )
    else:
        report(a.root, a.out)
