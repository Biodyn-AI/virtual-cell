"""Audit early isotope detectability among all searched genes in each physical series."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from repeat_turnover_6to7_data import SITES, physical_sources
from repeat_turnover_external_data import digest
from repeat_turnover_fractionation import physical_panel, search_protocol


def series_coverage(parts):
    sequence = set()
    observed = defaultdict(set)
    protocols = Counter()
    for part in parts:
        status = part["source_search"]["status"]
        protocols[status] += 1
        if status != "eligible" and (part["channel_traces"] or part["peptide_ratios"]):
            raise ValueError(
                "Protein measurement attached to unavailable identification search"
            )
        for gene, peptide, old, new in part["channel_traces"]:
            sequence.add((gene, peptide))
            detected = observed[gene]
            if old > 0:
                detected.add("old")
            if new > 0:
                detected.add("new")
    measured = physical_panel(parts)
    if not set(measured).issubset(observed):
        raise ValueError("Core ratio lacks a searched early gene")
    counts = {
        section: dict.fromkeys(("both", "old_only", "new_only", "neither"), 0)
        for section in ("with_core_ratio", "without_core_ratio")
    }
    categories = {
        frozenset({"old", "new"}): "both",
        frozenset({"old"}): "old_only",
        frozenset({"new"}): "new_only",
        frozenset(): "neither",
    }
    for gene, channels in observed.items():
        category = categories[frozenset(channels)]
        counts["with_core_ratio" if gene in measured else "without_core_ratio"][
            category
        ] += 1
    return {
        "fractions": {"total": len(parts), **protocols},
        "surveyed_genes": len(observed),
        "distinct_gene_sequences": len(sequence),
        **counts,
    }


def audit(root, site):
    receipt = json.loads((root / f"{site}_blind.json").read_text())[
        "physical_fractions"
    ]
    outputs = {}
    for label, rows in zip(
        SITES[site][1], physical_sources(root, site, "early"), strict=True
    ):
        parts = []
        for folder, mascot in rows:
            path = folder / "early_fraction.json"
            if receipt[str(path.relative_to(root))] != digest(path):
                raise ValueError(
                    "Early measurement no longer matches the original freeze"
                )
            part = json.loads(path.read_text())
            if "source_search" not in part:
                part["source_search"] = (
                    {"status": "eligible"}
                    if mascot is None
                    else search_protocol(mascot)
                )
            parts.append(part)
        outputs[label] = series_coverage(parts)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("site", choices=SITES)
    args = parser.parse_args()
    values = audit(args.root, args.site)
    destination = args.root / "controls" / f"{args.site}_early_detection.json"
    destination.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    print(json.dumps(values, indent=2))
