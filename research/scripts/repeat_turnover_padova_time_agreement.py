"""Measure temporal agreement between distinct Padova physical samples on identical backbones."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_colorado_zero_reference import correlations
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_data import permitted_genes
from repeat_turnover_sparse_source import save_json, save_npz


def resample_pairs(conditions, pairs):
    rng = np.random.default_rng(2741)
    n = len(conditions)
    counts = np.zeros((6000, n), int)
    for group in np.unique(conditions):
        which = np.flatnonzero(conditions == group)
        counts[:, which] = rng.multinomial(
            len(which), np.full(len(which), 1 / len(which)), size=len(counts)
        )
    out = {}
    for tag in ("within", "across"):
        keys = [
            (i, j)
            for i, j in pairs
            if (conditions[i] == conditions[j]) == (tag == "within")
        ]
        weights = np.column_stack([counts[:, i] * counts[:, j] for i, j in keys])
        values = np.array([pairs[k] for k in keys])
        denom = weights.sum(1)
        ok = denom > 0
        means = (weights[ok] @ values) / denom[ok]
        out[tag] = {
            "donor_pairs": len(keys),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "donor_draws": len(means),
        }
    return out


def evaluate(study, stage):
    allowed = permitted_genes(study, "padova", stage)
    native = study.parent / "2026-12-07-repeat-turnover-padova"
    with np.load(study / "padova_blind.npz") as z:
        physical = z["physical"]
        condition = z["condition"]
    receipts = {}
    slices = {}
    originals = {}
    registry = json.loads((native / "registered_samples.json").read_text())
    for i, d in enumerate(physical):
        for phase, h in (("early", 7.5), (stage, 24)):
            src = native / phase / (str(d) + ".npz")
            rec = [
                r
                for r in registry["records"]
                if r["subject"] == d.removeprefix("cell") and r["early"] == h
            ]
            if len(rec) != 1:
                raise ValueError("Unexpected physical Padova acquisition")
            originals[str(d) + "/" + str(h)] = {
                "filename": rec[0]["name"],
                "depositor_sha1": rec[0]["sha1"],
            }
            with np.load(src) as f:
                if phase == stage and not set(f["gene"].tolist()) <= allowed:
                    raise ValueError("Late gene outside registered scope")
                table = pd.DataFrame(
                    {
                        k: f[k]
                        for k in (
                            "gene",
                            "sequence",
                            "old",
                            "old_intensity",
                            "new_intensity",
                            "quantifications",
                        )
                    }
                )
            t = table[table.gene.isin(allowed)].set_index(["gene", "sequence"])
            if t.index.has_duplicates:
                raise ValueError("Duplicate physical backbone")
            # A single underlying isotope-pair measurement must reproduce its retained native ratio.
            one = t[t.quantifications == 1]
            if not np.allclose(
                one.old,
                one.old_intensity / (one.old_intensity + one.new_intensity),
                rtol=0,
                atol=1e-14,
            ):
                raise ValueError("Native light-to-total ratio differs")
            slices[(i, h)] = t.old
            receipts[str(src.relative_to(native))] = digest(src)
    if len({v["depositor_sha1"] for v in originals.values()}) != 2 * len(physical):
        raise ValueError(
            "Two timepoints unexpectedly reuse the same original physical database"
        )
    comparisons = {}
    contrasts = {}
    native_targets = {}
    for i, j in combinations(range(len(physical)), 2):
        fields = {
            "e1": slices[i, 7.5],
            "e2": slices[j, 7.5],
            "l1": slices[i, 24],
            "l2": slices[j, 24],
        }
        same = pd.concat(fields, axis=1, join="inner").dropna()
        body = same.groupby(level="gene").median()
        if len(body) < 3:
            raise ValueError("Insufficient matched proteins for the registered pair")
        gene = correlations(body)
        key = physical[i] + "/" + physical[j]
        native_targets[key] = body[["l1", "l2"]]
        comparisons[key] = {
            "same_clinical_group": bool(condition[i] == condition[j]),
            "genes": gene,
            "backbones": correlations(same),
        }
        contrasts[i, j] = gene["mean_rho_own_minus_cross"]
    dest = study / "sensitivity/zero_reference" / ("padova_" + stage + ".json")
    genes = sorted({g for pair in native_targets.values() for g in pair.index})
    sort_order = sorted(native_targets)
    save_npz(
        dest.with_name("padova_" + stage + "_target.npz"),
        {
            "ids": np.array(genes),
            "physical_pairs": np.array(sort_order),
            "within": np.array(
                [comparisons[p]["same_clinical_group"] for p in sort_order]
            ),
            "yield_by_pair": np.array(
                [native_targets[k].reindex(genes).to_numpy() for k in sort_order]
            ),
        },
    )
    save_json(
        dest,
        {
            "role": stage,
            "condition_by_donor": dict(
                zip(physical.tolist(), condition.tolist(), strict=True)
            ),
            "gene_summary": resample_pairs(condition, contrasts),
            "individual_donor_pairs": comparisons,
            "physical_sources": originals,
            "native_sha256": receipts,
            "source_registry_sha256": digest(native / "registered_samples.json"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("stage", choices=("calibration", "held"))
    args = cli.parse_args()
    (args.study / "sensitivity/zero_reference").mkdir(exist_ok=True, parents=True)
    evaluate(args.study, args.stage)
