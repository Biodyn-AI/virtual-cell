"""Rescore unchanged forecasts on matched independent isotope reference measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_peptide_turnover_mixed_review import combined
from repeat_peptide_turnover_transfer_score import PRIMARY, verified
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import NOMINEE, verify_release
from repeat_turnover_sparse_source import save_json


def losses(observed, pred, names, nominees):
    finite = np.isfinite(observed)
    if np.any(finite.any(1) != finite.all(1)):
        raise ValueError("A one-sided physical determination entered a paired scope")
    take = finite.all(1)
    actual = observed[take]
    values = pred[take]
    target = np.median(actual, axis=1)
    means = np.mean(abs(values - target[:, None]), axis=0)
    return {
        "paired_genes": int(take.sum()),
        "mae": dict(zip(names, means.tolist(), strict=True)),
        "physical_mae": {
            n: np.mean(abs(actual - values[:, names.index(n), None]), axis=0).tolist()
            for n in nominees
        },
    }


def score(root, peptide):
    verify_release(root)
    verified(peptide)
    signed = json.loads((peptide / "historical_time_controls/joint.json").read_text())
    if (
        not signed["holdout_closed"]
        or digest(peptide / "release.json") != signed["F33_core_sha256"]
    ):
        raise ValueError("Original peptide transfer was not prospectively closed")
    folder = root / "sensitivity/zero_reference"
    out = {
        "F27": digest(root / "release.json"),
        "F33": digest(peptide / "historical_time_controls/joint.json"),
        "sites": {},
    }
    for site in ("colorado", "colorado_diff", "padova"):
        target = folder / (site + "_held_target.npz")
        with (
            np.load(root / "models" / (site + "_issued.npz")) as lower,
            np.load(peptide / "models" / (site + "_issued.npz")) as top,
            np.load(peptide / "historical_time_controls" / (site + ".npz")) as extra,
            np.load(target) as q,
        ):
            names, pred = combined(top, extra, lower)
            index = {g: i for i, g in enumerate(lower["ids"])}
            if len(set(q["ids"])) != len(q["ids"]) or not set(q["ids"]) <= index.keys():
                raise ValueError(
                    "A reference-matched protein is absent from the frozen query"
                )
            keep = [index[g] for g in q["ids"]]
            values = pred[keep]
            nominees = ("original_budget/" + NOMINEE, PRIMARY)
            if site == "padova":
                rates = {}
                tags = q["physical_pairs"].tolist()
                for j, p in enumerate(tags):
                    rates[p] = losses(q["yield_by_pair"][j], values, names, nominees)
                summary = {}
                for name, take in (
                    ("within_clinical_group", q["within"]),
                    ("across_clinical_group", ~q["within"]),
                ):
                    keys = np.array(tags)[take]
                    summary[name] = {
                        m: float(np.mean([rates[p]["mae"][m] for p in keys]))
                        for m in names
                    }
                record = {"physical_pairs": rates, "equal_donor_pair_mae": summary}
            else:
                record = {
                    k: losses(q[k], values, names, nominees)
                    for k in (
                        "registered",
                        "swap_late_reference",
                        "mean_both_references",
                    )
                }
            out["sites"][site] = {
                "numerical_targets_sha256": digest(target),
                "observed_sources_sha256": digest(folder / (site + "_held.json")),
                "registered_nominees": list(nominees),
                "assays": record,
            }
    save_json(folder / "all_frozen_model_errors.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("peptide", type=Path)
    a = cli.parse_args()
    score(a.original, a.peptide)
