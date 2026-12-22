"""Audit whether a held gene was absent from both earlier source banks and Munich peptides."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_mixed_review import combined
from repeat_peptide_turnover_transfer_data import SITES, SOURCE
from repeat_peptide_turnover_transfer_fit import NOMINEE
from repeat_peptide_turnover_transfer_score import verified
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import physical_target, verify_release


def novel_rows(local, panel):
    if not np.array_equal(local["ids"], panel["ids"]):
        raise ValueError("Held peptide panel disagrees with original gene roster")
    position = panel["measures"].tolist().index("gene_observed")
    prior = panel["measured"][:, position]
    if not np.isfinite(prior).all() or not np.isin(prior, [0, 1]).all():
        raise ValueError("The Munich same-gene coverage flag is indeterminate")
    return ~local["anchor"] & local["novel_to_prior_assays"] & (prior == 0)


def registration(root):
    original = root.parent / SOURCE
    if (original / "release.json").exists():
        raise ValueError("The new-source membership check must precede held release")
    assays = {}
    for site in SITES:
        p = root / "models" / (site + "_peptides.npz")
        l = original / (site + "_local.npz")
        with np.load(l) as z, np.load(p) as x:
            ids = z["ids"][novel_rows(z, x)].tolist()
            assays[site] = {
                "early_ids": ids,
                "original_novel_held": int(
                    (~z["anchor"] & z["novel_to_prior_assays"]).sum()
                ),
                "local_sha256": digest(l),
                "peptide_matrix_sha256": digest(p),
            }
    immutable(root / "strict_gene_novelty_registration.json", assays)


def score(root):
    verified(root)
    orig = root.parent / SOURCE
    verify_release(orig)
    enrolled = json.loads((root / "strict_gene_novelty_registration.json").read_text())
    out = {}
    for site in SITES:
        with (
            np.load(root / "models" / (site + "_issued.npz")) as peptide,
            np.load(root / "historical_time_controls" / (site + ".npz")) as extra,
            np.load(orig / "models" / (site + "_issued.npz")) as lower,
            np.load(orig / (site + "_truth.npz")) as truth,
            np.load(orig / (site + "_local.npz")) as local,
        ):
            if not np.array_equal(local["ids"], truth["ids"]) or not np.array_equal(
                local["ids"][~local["anchor"]], peptide["ids"]
            ):
                raise ValueError("Registered receiving genes differ")
            names, predict = combined(peptide, extra, lower)
            subset = np.isin(peptide["ids"], enrolled[site]["early_ids"])
            target = physical_target(
                truth["late"][~local["anchor"]][subset],
                np.arange(len(truth["physical"])),
            )
            ok = np.isfinite(target)
            loss = (
                abs(predict[subset][ok] - target[ok, None]).mean(0) if ok.any() else []
            )
            out[site] = {
                "issued": int(subset.sum()),
                "measurable": int(ok.sum()),
                "nominee": "classical/" + NOMINEE,
                "mae": dict(zip(names, loss, strict=bool(ok.any()))),
            }
    immutable(root / "strict_gene_novelty_scores.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["register", "score"])
    args = cli.parse_args()
    (registration if args.stage == "register" else score)(args.root)
