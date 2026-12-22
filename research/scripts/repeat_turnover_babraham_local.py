"""Issue only local-calibration 24-hour gene fractions for Babraham's author-group budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_groups import early_groups
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def local_targets(panel, source, level):
    genes = panel["gene"].tolist()
    observed = source["gene"].tolist()
    physical = panel["physical"].tolist()
    source_units = source["physical"].tolist()
    cal = np.array([role(gene) for gene in genes])
    if (
        len(set(genes)) != len(genes)
        or len(set(observed)) != len(observed)
        or not np.array_equal(cal, panel["anchor"])
    ):
        raise ValueError("Ambiguous input genes or changed global calibration role")
    if (
        any(not role(gene) for gene in observed)
        or len(set(source_units)) != 3
        or sorted(physical) != sorted(source_units)
    ):
        raise ValueError("Unexpected receiving gene or physical culture")
    output = np.full((len(genes), len(physical)), np.nan)
    rows = {gene: i for i, gene in enumerate(genes)}
    for i, gene in enumerate(observed):
        if gene in rows:
            output[rows[gene]] = source[f"ms{level}_old"][
                i, [source_units.index(s) for s in physical]
            ]
    if np.isfinite(output[~cal]).any():
        raise ValueError("Receiving gene has a 24-hour label")
    return output


def project(root):
    registration = json.loads((root / "registration.json").read_text())
    roster = json.loads((root / "author_group_early_roster.json").read_text())
    book = root / "source/Human.xlsx"
    if digest(book) != registration["sha256"]["Human.xlsx"]:
        raise ValueError("Original source changed")
    panels = {}
    allowed = set()
    for level in (1, 2):
        path = root / f"author_group_ms{level}_blind.npz"
        if digest(path) != roster["panels"][str(level)]["sha256"]:
            raise ValueError("Previously issued six-hour roster changed")
        with np.load(path) as z:
            panel = dict(z)
        genes = panel["gene"]
        mask = np.array([role(g) for g in genes])
        if len(set(genes)) != len(genes) or not np.array_equal(mask, panel["anchor"]):
            raise ValueError("Early gene roles differ")
        panels[level] = panel
        allowed.update(genes[mask])
    source, totals = early_groups(
        book, registration["header"], registration["physical_runs"]["24"], allowed
    )
    receipt = {
        "original_workbook_sha256": digest(book),
        "prespecified_early_roster_sha256": digest(
            root / "author_group_early_roster.json"
        ),
        "permitted_unique_calibration_genes": len(allowed),
        "eligible_source_rows": totals["unambiguous_input_rows"],
        "levels": {},
    }
    for level, panel in panels.items():
        y = local_targets(panel, source, level)
        out = root / f"author_group_ms{level}_local.npz"
        save_npz(out, panel | {"late_cal": y})
        receipt["levels"][str(level)] = {
            "sha256": digest(out),
            "rows": len(y),
            "observed_calibration_genes": int(np.isfinite(y).any(axis=1).sum()),
            "calibration_observations_by_culture": np.isfinite(y).sum(axis=0).tolist(),
            "held_values": int(np.isfinite(y[~panel["anchor"]]).sum()),
        }
    save_json(root / "author_group_calibration.json", receipt)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    print(json.dumps(project(args.root), indent=2))
