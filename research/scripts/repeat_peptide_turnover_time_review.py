"""Combine independently frozen early-only and full peptide banks for the strict all-rivals test."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_transfer_data import SITES, SOURCE
from repeat_peptide_turnover_transfer_score import (
    PRIMARY,
    evaluate,
    validate_bank,
    verified,
)
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import verify_release


def close(root):
    original = root.parent / SOURCE
    if (original / "release.json").exists():
        raise ValueError("Original source open before additional time controls")
    verified(root)
    folder = root / "historical_time_controls"
    receipt = json.loads((folder / "release.json").read_text())
    if not receipt["holdout_closed"] or set(receipt["sites"]) != set(SITES):
        raise ValueError("Unsealed time controls")
    count = {}
    for site in SITES:
        p = folder / (site + ".npz")
        if digest(p) != receipt["sites"][site]["predictor_sha256"]:
            raise ValueError("Historical time-control forecast drift")
        with (
            np.load(p) as additional,
            np.load(root / "models" / (site + "_issued.npz")) as earlier,
        ):
            validate_bank(additional, earlier["ids"], earlier["anchors"])
            count[site] = len(earlier["names"]) + len(additional["names"])
    if (original / "release.json").exists():
        raise ValueError("Original release arrived during combined verification")
    immutable(
        folder / "joint.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "holdout_closed": True,
            "nominee": PRIMARY,
            "F33_core_sha256": digest(root / "release.json"),
            "additional_sha256": digest(folder / "release.json"),
            "methods": count,
        },
    )


def score(root):
    folder = root / "historical_time_controls"
    joint = json.loads((folder / "joint.json").read_text())
    rec = json.loads((folder / "release.json").read_text())
    if (
        not joint["holdout_closed"]
        or digest(folder / "release.json") != joint["additional_sha256"]
        or digest(root / "release.json") != joint["F33_core_sha256"]
    ):
        raise ValueError("Combined F33 forecast signature differs")
    verified(root)
    orig = root.parent / SOURCE
    verify_release(orig)
    annotate = json.loads((orig / "complexes.json").read_text())
    out = {
        "sites": {},
        "nominee": PRIMARY,
        "time_augmentation_receipt": digest(folder / "joint.json"),
    }
    for site in SITES:
        p = folder / (site + ".npz")
        if digest(p) != rec["sites"][site]["predictor_sha256"]:
            raise ValueError("Time-control signature differs")
        with (
            np.load(p) as additional,
            np.load(root / "models" / (site + "_issued.npz")) as bank,
            np.load(orig / (site + "_truth.npz")) as truth,
            np.load(orig / (site + "_local.npz")) as local,
        ):
            ids = bank["ids"]
            select = ~local["anchor"]
            validate_bank(additional, ids, bank["anchors"])
            if (
                not np.array_equal(local["ids"][select], ids)
                or not np.array_equal(truth["ids"], local["ids"])
                or not np.array_equal(truth["physical"], local["physical"])
            ):
                raise ValueError(
                    "A physical or gene identity differs at native release"
                )
            names = bank["names"].tolist() + [
                "historical_time/" + n for n in additional["names"]
            ]
            pred = np.c_[bank["values"], additional["values"]]
            scoring = evaluate(
                truth["late"][select],
                pred,
                names,
                ids,
                local["condition"],
                local["physical"],
                annotate,
                6000,
            )
            out["sites"][site] = {
                "method_order": names,
                "all": scoring,
                "truth_sha256": digest(orig / (site + "_truth.npz")),
            }
    immutable(folder / "combined_scores.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["seal", "score"])
    args = cli.parse_args()
    {"seal": close, "score": score}[args.stage](args.root)
