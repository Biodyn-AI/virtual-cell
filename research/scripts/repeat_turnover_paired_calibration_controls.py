"""Refit the original peptide predictor and its full conventional field on the same development folds."""

import argparse
import os
from pathlib import Path

import numpy as np
from repeat_peptide_turnover_transfer_remote import run
from repeat_turnover_external_data import digest
from repeat_turnover_nagoya_review import control_path
from repeat_turnover_sparse_source import save_json, save_npz


def anchor_panel(source, ids):
    keep = source["anchor"]
    if not np.array_equal(source["ids"][keep], ids):
        raise ValueError("Original calibration gene scope differs")
    gene_fields = ("ids", "y", "q", "focus", "X", "peptide_X", "measured")
    matrix = {key: source[key][keep] for key in gene_fields}
    # These are feature labels, one per column of the measured matrix.
    matrix["measures"] = source["measures"]
    return matrix


def refit(original, development, site, host):
    os.environ["VHCELL_SSH_CONTROL"] = control_path(host)
    calibrated = development / (site + "_crossfit.npz")
    path = original / "models" / (site + "_peptides.npz")
    with np.load(path) as a, np.load(calibrated) as b:
        matrix = anchor_panel(a, b["ids"])
        fold = b["fold"]
        new = {n: v for n, v in zip(b["names"], b["values"].T, strict=True)}
    bank = {}
    for f in range(4):
        test = fold == f
        source = matrix | {"anchor": ~test, "y": np.where(test, np.nan, matrix["y"])}
        out = run(source, host)
        for name, value in out.items():
            dest = bank.setdefault("original/" + name, np.full(len(test), np.nan))
            dest[test] = value
    for new_id in ("peptide_unweighted", "peptide_detection_weighted"):
        for weight in (0.25, 0.5, 0.75):
            bank[f"blend/{new_id}/{weight}"] = (1 - weight) * bank[
                "original/nominee/half_prior_half_full"
            ] + weight * new[new_id]
    bank.update({"paired/" + n: v for n, v in new.items()})
    names = sorted(bank)
    values = np.column_stack([bank[n] for n in names])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete original or combined model field")
    dest = development / (site + "_original_components.npz")
    save_npz(
        dest,
        {
            "ids": matrix["ids"],
            "fold": fold,
            "names": np.array(names),
            "values": values,
        },
    )
    measured = np.isfinite(matrix["y"])
    loss = abs(values[measured] - matrix["y"][measured, None])
    save_json(
        dest.with_suffix(".json"),
        {
            "n_genes": int(measured.sum()),
            "execution": host,
            "original_sha256": digest(path),
            "paired_crossfit_sha256": digest(calibrated),
            "predictions_sha256": digest(dest),
            "mae": dict(zip(names, loss.mean(0).tolist(), strict=True)),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("development", type=Path)
    cli.add_argument("site", choices=("padova", "colorado", "colorado_diff"))
    cli.add_argument("--host", default="ihor1")
    args = cli.parse_args()
    refit(args.original, args.development, args.site, args.host)
