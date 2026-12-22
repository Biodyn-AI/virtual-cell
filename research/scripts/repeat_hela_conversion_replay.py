"""Recompute both laboratory comparisons directly from the released native archives."""

import argparse
import csv
import gzip
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

from repeat_erk_pulse_source import digest


def lookup_native(path, selected):
    keys = set(selected)
    found = {}
    with gzip.open(path, "rt") as stream:
        rows = csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")
        for row in rows:
            gene = row["Name"].partition(".")[0].partition("_")[0]
            contig = row["Chromosome"].removeprefix("chr")
            key = (gene, "M" if contig == "MT" else contig, row["Strand"], int(row["Start"]), int(row["End"]))
            if key not in keys:
                continue
            numbers = tuple(int(row[column]) for column in ("ReadCount", "CoverageOnTs", "ConversionsOnTs", "Tcontent"))
            if not (0 <= numbers[2] <= numbers[1]) or min(numbers) < 0:
                raise ValueError(f"Invalid native row {key}")
            if found.setdefault(key, numbers) != numbers:
                raise ValueError(f"Conflicting source rows for {key}")
    if found.keys() != keys:
        raise ValueError("The re-read source omits an issued gene")
    return [found[key] for key in selected]


def replay(root):
    from repeat_dry_mass_score import immutable

    scores = json.loads((root / "held_scores.json").read_text())
    receipt = json.loads((root / "sealed_forecasts.json").read_text())
    sources = json.loads((root / "original_archives/source_receipts.json").read_text())
    if not (root / "issued_recovery.json").is_file() or digest(root / "parts/complete.npz") != receipt["bank"]:
        raise ValueError("Missing or different issued forecast bank")
    with np.load(root / "parts/complete.npz") as bank:
        predictions = dict(zip(bank["ids"], bank["values"], strict=True))
        names = bank["names"].tolist()
    with np.load(root / "inputs/roster.npz") as archive:
        roster = dict(archive)
    all_keys, cultures = {}, {}
    for site, coord in (("Basel", "basel_interval"), ("Wang", "other_interval")):
        rows = np.flatnonzero(~roster["train"])
        all_keys[site] = [(roster["genes"][i], roster["chrom"][i], roster["strand"][i], *roster[coord][i]) for i in rows]
        cultures[site] = []
        for acc in scores["sources"][site]["samples"]:
            path = root / "original_archives" / sources[acc]["name"]
            if digest(path) != sources[acc]["sha256"] or sources[acc]["sha256"] != scores["sources"][site]["sha256"][acc]:
                raise ValueError("The native conversion table has changed")
            cultures[site].append(lookup_native(path, all_keys[site]))
        with np.load(root / "held" / (site + "_receiving.npz")) as projected:
            if not np.array_equal(np.swapaxes(cultures[site], 0, 1), projected["counts"]):
                raise ValueError("Native count reprojection disagrees")
    def observed(site, indices):
        measured = {}
        for j, (gene, *_coords) in enumerate(all_keys[site]):
            covered = sum(cultures[site][r][j][1] for r in indices)
            if covered:
                measured[gene] = sum(cultures[site][r][j][2] for r in indices) / covered
        return measured

    truth = {site: observed(site, range(len(tables))) for site, tables in cultures.items()}
    common = truth["Basel"].keys() & truth["Wang"].keys()
    max_error, checks = 0., 0

    def audit(site, measured, genes, expected):
        nonlocal max_error, checks
        for j in range(len(names)):
            mae = math.fsum(abs(predictions[site + "/" + g][j] - measured[g]) for g in genes) / len(genes)
            max_error = max(max_error, abs(mae - expected[j]))
            checks += 1

    for site, summary in scores["sites"].items():
        if len(truth[site]) != summary["measured_genes"]:
            raise ValueError("Different receiving cohort")
        for panel, genes in (("measured", truth[site].keys()), ("common", common)):
            expected = summary["panels"][panel]["mae"]
            audit(site, truth[site], genes, [expected[n] for n in names])
    for triple in product(range(3), repeat=3):
        measured = observed("Basel", triple)
        record = scores["Basel_culture_triples"]["/".join(map(str, triple))]
        if len(measured) != record["genes"]:
            raise ValueError("Different culture resample size")
        audit("Basel", measured, measured.keys(), record["mae"])
    if max_error > 2e-13 or checks != len(names) * 31:
        raise ValueError(f"Independent replay disagrees by {max_error}")
    immutable(root / "score_replay.json", {"scores": digest(root / "held_scores.json"), "issued": receipt["bank"],
              "source_sha256": {k: v["sha256"] for k, v in sources.items()}, "methods": len(names),
              "complete_physical_count_arrays_verified": 2, "independent_mae_checks": checks,
              "maximum_absolute_difference": max_error})
    print(checks, max_error, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    replay(cli.parse_args().root)
