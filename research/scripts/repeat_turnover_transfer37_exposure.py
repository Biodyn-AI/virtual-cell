"""Measure coverage on gene identities absent from prior measured turnover panels."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_mixed_review import combined
from repeat_peptide_turnover_transfer_data import REFERENCE
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import physical_target
from repeat_turnover_transfer37_score import verify_release
from repeat_turnover_transfer37_source import PANELS


def classify(early, historical_peptides, babraham_early):
    held = early["ids"][~early["anchor"] & early["novel_to_prior_assays"]]
    historical = sorted(set(held.tolist()) - historical_peptides)
    return {
        "preexisting_earlier_assay_flag": sorted(held.tolist()),
        "historically_unseen": historical,
        "also_unseen_in_babraham_early": sorted(set(historical) - babraham_early),
    }


def register(root):
    if (root / "release.json").exists() or any(
        (root / (s + "_truth.npz")).exists() for s in PANELS
    ):
        raise ValueError("Held outcomes already available")
    prior = root.parent / REFERENCE / "peptide_reference.npz"
    other = (
        root.parent / "2026-12-07-repeat-turnover-babraham/author_group_ms2_blind.npz"
    )
    with np.load(prior) as p, np.load(other) as e:
        known = set(p["gene"].tolist())
        early_only = set(e["ids"].tolist())
    out = {
        "reference_sha256": digest(prior),
        "babraham_early_sha256": digest(other),
        "source_registration_sha256": digest(root / "source_registration.json"),
        "sites": {},
    }
    inputs = json.loads((root / "source_registration.json").read_text())
    for site in PANELS:
        path = root / (site + "_blind.npz")
        if digest(path) != inputs[site]["blind_sha256"]:
            raise ValueError("Previously enrolled early distribution changed")
        with np.load(path) as panel:
            out["sites"][site] = classify(panel, known, early_only)
    immutable(root / "checks/previously_unseen_genes.json", out)


def score(root):
    verify_release(root)
    registration = root / "checks/previously_unseen_genes.json"
    scopes = json.loads(registration.read_text())
    out = {"registration_sha256": digest(registration), "sites": {}}
    for site in PANELS:
        with (
            np.load(root / (site + "_truth.npz")) as truth,
            np.load(root / "models" / (site + "_issued.npz")) as lower,
            np.load(root / "peptide/models" / (site + "_issued.npz")) as pep,
            np.load(root / "peptide/models" / (site + "_time_controls.npz")) as clock,
        ):
            query = ~truth["anchor"]
            ids = truth["ids"][query]
            if (
                not np.array_equal(ids, pep["ids"])
                or np.isfinite(truth["late"][~query]).any()
            ):
                raise ValueError("Unexpected held physical roster")
            names, bank = combined(pep, clock, lower)
            endpoint = physical_target(
                truth["late"][query], np.arange(len(truth["physical"]))
            )
            site_report = {}
            for name, genes in scopes["sites"][site].items():
                eligible = np.isin(ids, genes)
                observed = eligible & np.isfinite(endpoint)
                if eligible.sum() != len(genes):
                    raise ValueError("Enrolled novel gene unavailable")
                error = (
                    np.abs(bank[observed] - endpoint[observed, None]).mean(0)
                    if observed.any()
                    else []
                )
                site_report[name] = {
                    "enrolled": len(genes),
                    "observed": int(observed.sum()),
                    "mae": dict(zip(names, error, strict=bool(observed.any()))),
                }
            out["sites"][site] = site_report
    immutable(root / "checks/previously_unseen_gene_errors.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("register", "score"))
    args = cli.parse_args()
    (register if args.stage == "register" else score)(args.root)
