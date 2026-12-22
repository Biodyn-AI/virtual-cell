"""Freeze native neural-progenitor inputs from source-verified, six-hour isotope pairs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_agreement import verify
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def native_panel(cultures, historical, multichemistry):
    if set(cultures) != set("ABC"):
        raise ValueError("All three named physical cultures required")
    by_culture = {}
    rows = []
    names = set()
    for unit, source in sorted(cultures.items()):
        groups = defaultdict(dict)
        for gene, sequence, old in source["peptide_ratios"]:
            if sequence in groups[gene] or not 0 < old < 1:
                raise ValueError(
                    "Duplicate backbone or invalid physical isotope fraction"
                )
            groups[gene][sequence] = old
        selected = {g: v for g, v in groups.items() if len(v) >= 2}
        if {
            g: float(np.median(list(v.values()))) for g, v in selected.items()
        } != source["genes"]:
            raise ValueError("Independent backbone medians differ from the source")
        by_culture[unit] = selected
        names.update(selected)
        rows.extend(
            (g, seq, unit, val)
            for g, measurements in sorted(selected.items())
            for seq, val in sorted(measurements.items())
        )
    genes = np.array(sorted(names), dtype=str)
    shape = (len(genes), 3)
    early = np.full(shape, np.nan)
    counts = np.zeros(shape, dtype=int)
    spread = np.full(shape, np.nan)
    indices = {g: i for i, g in enumerate(genes)}
    for j, unit in enumerate("ABC"):
        for gene, measured in by_culture[unit].items():
            i = indices[gene]
            values = np.asarray(list(measured.values()))
            early[i, j] = np.median(values)
            counts[i, j] = len(values)
            spread[i, j] = np.median(np.abs(values - early[i, j]))
    repeated = np.sum(np.isfinite(early), axis=1) > 1
    cv = np.full(len(genes), np.nan)
    cv[repeated] = np.nanstd(early[repeated], axis=1, ddof=1) / np.nanmean(
        early[repeated], axis=1
    )
    previously_seen = historical | multichemistry
    panel = {
        "ids": genes,
        "gene": genes,
        "group": genes,
        "anchor": np.array([role(g) for g in genes], dtype=bool),
        "hours": np.full(len(genes), 6.0),
        "physical": np.array(list("ABC")),
        "condition": np.repeat("day 4 neural progenitors", 3),
        "early": early,
        "early_rsd": cv,
        "peptides": counts,
        "peptide_mad": spread,
        "prior_before_multichemistry": np.array([g in historical for g in genes]),
        "prior_multichemistry": np.array([g in multichemistry for g in genes]),
        "novel_to_prior_assays": np.array([g not in previously_seen for g in genes]),
    }
    peptides = {
        k: np.array([row[j] for row in rows], dtype=float if k == "old" else str)
        for j, k in enumerate(("gene", "sequence", "rep", "old"))
    }
    return panel, peptides


def shared_physical(panels, field):
    """Return original query genes and named cultures measured by every source view."""
    indexed = []
    roles = {}
    for panel in panels:
        ids = panel["ids"].tolist()
        units = panel["physical"].tolist()
        if len(set(ids)) != len(ids) or sorted(units) != list("ABC"):
            raise ValueError("Ambiguous physical or gene identifiers")
        for gene, calibration in zip(ids, panel["anchor"].tolist(), strict=True):
            if roles.setdefault(gene, calibration) != calibration:
                raise ValueError("Inconsistent calibration roles across assays")
        values = panel[field][:, [units.index(unit) for unit in "ABC"]]
        indexed.append(
            {g: np.isfinite(row) for g, row in zip(ids, values, strict=True)}
        )
    genes = sorted(set.intersection(*(set(rows) for rows in indexed)))
    genes = np.array([g for g in genes if not roles[g]], dtype=str)
    if not len(genes):
        return genes, np.zeros((0, 3), dtype=bool)
    present = np.logical_and.reduce([[rows[g] for g in genes] for rows in indexed])
    keep = present.any(axis=1)
    return genes[keep], present[keep]


def issue(root, previous):
    prior_file = previous / "previous_gene_exposure.json"
    neuron_file = previous / "previous_neuronal_identities.json"
    prior = json.loads(prior_file.read_text())
    history = (
        set(prior["earlier_turnover_genes"])
        | set(prior["colorado_rate_table_or_alias"])
        | set(json.loads(neuron_file.read_text())["genes"])
    )
    multi = set()
    dependencies = {p.name: digest(p) for p in (prior_file, neuron_file)}
    for site in ("padova", "colorado", "colorado_diff"):
        path = previous / f"{site}_early_physical.npz"
        dependencies[path.name] = digest(path)
        with np.load(path) as z:
            multi.update(z["gene"].tolist())
    cultures = {}
    receipts = {}
    for unit in "ABC":
        directory = root / "native_early" / unit
        check = verify(root, unit)
        receipts[unit] = check["native_receipt_sha256"]
        cultures[unit] = json.loads((directory / "native_peptides.json").read_text())
    panel, peptides = native_panel(cultures, history, multi)
    if not len(panel["gene"]):
        raise ValueError("No qualifying physical genes")
    early = root / "native_blind.npz"
    sequence = root / "native_early_peptides.npz"
    save_npz(early, panel)
    save_npz(sequence, peptides)
    panels = [panel]
    for level in (1, 2):
        path = root / f"author_group_ms{level}_blind.npz"
        dependencies[path.name] = digest(path)
        with np.load(path) as fields:
            panels.append(
                {k: fields[k] for k in ("ids", "physical", "anchor", "early")}
            )
    common_genes, common_cells = shared_physical(panels, "early")
    common = root / "native_common_early.npz"
    save_npz(
        common,
        {"ids": common_genes, "physical": panel["physical"], "mask": common_cells},
    )
    held = ~panel["anchor"]
    summary = {
        "early_sha256": digest(early),
        "peptides_sha256": digest(sequence),
        "original_native_receipts": receipts,
        "historical_identity_sha256": dependencies,
        "early_genes": len(held),
        "held": int(held.sum()),
        "calibration": int((~held).sum()),
        "previously_unseen_held": int(np.sum(held & panel["novel_to_prior_assays"])),
        "held_early_by_culture": np.isfinite(panel["early"][held]).sum(axis=0).tolist(),
        "common_query_genes": len(common_genes),
        "common_early_physical_counts": common_cells.sum(axis=0).tolist(),
        "common_early_sha256": digest(common),
    }
    save_json(root / "native_early_roster.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    print(json.dumps(issue(args.root, args.previous), indent=2))
