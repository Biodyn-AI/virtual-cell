"""Freeze six-hour protein-group rosters and historical exposure for the Babraham extension."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_6to7_data import role
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def group_panel(group, level, history, multichemistry):
    genes = group["gene"].astype(str)
    physical = group["physical"].astype(str)
    early = group[f"ms{level}_old"]
    count = group[f"ms{level}_groups"]
    if len(set(genes)) != len(genes) or not np.array_equal(physical, list("ABC")):
        raise ValueError("Unexpected gene or physical series identifiers")
    if early.shape != (len(genes), 3) or not np.array_equal(
        np.isfinite(early), count > 0
    ):
        raise ValueError("Protein-group evidence and reported early fractions disagree")
    # The author table has no backbone counts. Preserve each actually reported
    # group's separate level of evidence for downstream equal-input models.
    observed = np.isfinite(early).any(axis=1)
    genes = genes[observed]
    old = early[observed]
    repeated = np.isfinite(old).sum(1) > 1
    cv = np.full(len(genes), np.nan)
    cv[repeated] = np.nanstd(old[repeated], axis=1, ddof=1) / np.nanmean(
        old[repeated], axis=1
    )
    return {
        "ids": genes,
        "gene": genes,
        "group": genes,
        "anchor": np.array([role(s) for s in genes]),
        "hours": np.full(len(genes), 6.0),
        "physical": physical,
        "condition": np.array(["day 4 neural progenitors"] * 3),
        "early": old,
        "early_rsd": cv,
        "source_group_count": count[observed],
        "old_intensity": group[f"ms{level}_light"][observed],
        "new_intensity": group[f"ms{level}_heavy"][observed],
        "prior_before_multichemistry": np.array([s in history for s in genes]),
        "prior_multichemistry": np.array([s in multichemistry for s in genes]),
        "novel_to_prior_assays": np.array(
            [s not in history and s not in multichemistry for s in genes]
        ),
    }


def issue(root, previous):
    sources = {}
    pre = previous / "previous_gene_exposure.json"
    old = json.loads(pre.read_text())
    neurons = previous / "previous_neuronal_identities.json"
    history = (
        set(old["earlier_turnover_genes"])
        | set(old["colorado_rate_table_or_alias"])
        | set(json.loads(neurons.read_text())["genes"])
    )
    sources.update({p.name: digest(p) for p in (pre, neurons)})
    multichemistry = set()
    for site in ("padova", "colorado", "colorado_diff"):
        path = previous / f"{site}_early_physical.npz"
        sources[path.name] = digest(path)
        with np.load(path) as earlier:
            multichemistry.update(earlier["gene"].astype(str))
    path = root / "author_group_early.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["output_sha256"] != digest(path) or receipt[
        "source_registration_sha256"
    ] != digest(root / "registration.json"):
        raise ValueError(
            "Six-hour protein-group archive or source registration changed"
        )
    summary = {
        "early_source_sha256": receipt["output_sha256"],
        "earlier_sources_sha256": sources,
        "panels": {},
    }
    with np.load(path) as groups:
        for level in (2, 1):
            panel = group_panel(groups, level, history, multichemistry)
            out = root / f"author_group_ms{level}_blind.npz"
            save_npz(out, panel)
            held = ~panel["anchor"]
            summary["panels"][str(level)] = {
                "sha256": digest(out),
                "genes": len(held),
                "held": int(held.sum()),
                "calibration": int(panel["anchor"].sum()),
                "novel_held": int((held & panel["novel_to_prior_assays"]).sum()),
                "held_by_physical": np.isfinite(panel["early"][held]).sum(0).tolist(),
                "calibration_by_physical": np.isfinite(panel["early"][~held])
                .sum(0)
                .tolist(),
            }
    save_json(root / "author_group_early_roster.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    issue(args.root, args.previous)
