"""Freeze and score external single-cell RNA recovery predictions in GSE147405."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

LINES = ("A549", "DU145", "MCF7", "OVCA420")
LIGANDS = ("TGFB1", "EGF", "TNF")
TIMES = ("8h_rm", "1d_rm", "3d_rm")
OFF = np.array([1/3, 1., 3.])
GRID = (.125, .25, .5, 1., 2., 4., 8., 16., 32.)


def split_controls(groups):
    halves = [set(), set()]
    for names in groups.values():
        for i, name in enumerate(sorted(names, key=lambda s: hashlib.sha256(s.encode()).digest())):
            halves[i % 2].add(name)
    return tuple(halves)


def curves(seed, half_days):
    retained = 2 ** (-OFF[:, None] / half_days)
    return np.log2(1 + np.expm1(np.log(2) * seed) * retained)


def counts(directory, line, ligand, freeze):
    prefix = f"GSE147405_{line}_{ligand}_TimeCourse_"
    with gzip.open(directory / (prefix + "metadata.csv.gz"), "rt") as stream:
        meta = {r[""]: r for r in csv.DictReader(stream)}
    groups = defaultdict(list)
    for cell, row in meta.items():
        if (row["CellLine"], row["Treatment"], row["Doublet"]) != (line, ligand, "Singlet"):
            raise ValueError(f"Unexpected cell annotation in {prefix}")
        if row["Time"] == "0d":
            groups[row["Mix"]].append(cell)
    halves = split_controls(groups)
    labels = ("ctrl_a", "ctrl_b", "7d") if freeze else TIMES
    members = {label: (halves[0] if label == "ctrl_a" else halves[1] if label == "ctrl_b"
                       else {c for c, r in meta.items() if r["Time"] == label}) for label in labels}
    totals, genes = [], []
    with gzip.open(directory / (prefix + "UMI_matrix.csv.gz"), "rt") as stream:
        cells = next(csv.reader([next(stream)]))[1:]
        if len(cells) != len(meta) or set(cells) != meta.keys():
            raise ValueError("Cell count columns disagree with metadata")
        subsets = [np.array([i for i, cell in enumerate(cells) if cell in members[k]]) for k in labels]
        if any(len(s) == 0 for s in subsets):
            raise ValueError("Empty clock or baseline split")
        for physical_row in stream:
            symbol, values = physical_row.split(",", 1)
            numeric = np.fromstring(values, dtype=np.int64, sep=",")
            if len(numeric) != len(cells) or numeric.min() < 0:
                raise ValueError("Invalid UMI row")
            genes.append(symbol.strip('"'))
            totals.append([int(numeric[ix].sum()) for ix in subsets])
    if len(set(genes)) != len(genes):
        raise ValueError("Repeated feature in submitted UMI matrix")
    return {"genes": genes, "clocks": labels, "counts": totals,
            "cells": {k: len(v) for k, v in members.items()}}


def save(path, value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(payload, mtime=0))


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_inputs(directory, output):
    # Only aggregate untreated cells and the seven-day exposure in this stage.
    seeds, digests = {}, {}
    for line in LINES:
        seeds[line] = {}
        for ligand in LIGANDS:
            seeds[line][ligand] = counts(directory, line, ligand, True)
    for name in sorted(directory.glob("GSE147405*TimeCourse*.csv.gz")):
        digests[name.name] = hash_file(name)
    if len(digests) != 24:
        raise ValueError("Incomplete deposited input set")
    save(output, {"seeds": seeds, "sha256": digests, "model_code_sha256": hash_file(Path(__file__))})


def compare(seed, held, panel, floor, control):
    if seed["genes"] != held["genes"]:
        raise ValueError("Changed feature order since registration")
    starting = np.array(seed["counts"])
    recovery = np.array(held["counts"])
    keep = np.minimum(starting.min(axis=1), recovery.min(axis=1)) >= floor
    if panel is not None:
        keep &= np.array([g in panel for g in seed["genes"]])
    if not keep.any():
        return {"genes": 0}
    initial = np.log2(starting[keep] / starting.sum(axis=0))
    outcome = np.log2(recovery[keep] / recovery.sum(axis=0)).T - initial[:, 1-control]
    anchor = initial[:, 2] - initial[:, control]
    fixed = {"untreated": np.zeros_like(anchor), "persistence": anchor,
             "half_amplitude": np.log2((1 + 2**anchor)/2)}
    predicted = {**fixed, "MCF10A_duration": curves(anchor, 3.5),
                 **{f"days_{half:g}": curves(anchor, half) for half in GRID}}
    return {"genes": int(keep.sum()), "clock_mae": {
        model: np.mean(abs(outcome - forecast), axis=1).tolist() for model, forecast in predicted.items()}}


def evaluate(directory, seed_path, model_results):
    registration = read(seed_path)
    if hash_file(Path(__file__)) != registration["model_code_sha256"]:
        raise ValueError("Cross-line predictor changed after registration")
    for name, sha in registration["sha256"].items():
        if hash_file(directory / name) != sha:
            raise ValueError("Changed deposited input " + name)
    enrolled = set(read(model_results / "tgfb_lab_consensus_fit.json.gz")["gains"])
    sections, cell_counts = {}, {}
    for line in LINES:
        cell_counts[line] = {}
        for ligand in LIGANDS:
            seed = registration["seeds"][line][ligand]
            held = counts(directory, line, ligand, False)
            cell_counts[line][ligand] = {**seed["cells"], **held["cells"]}
            for control in (0, 1):
                for floor in (10, 30):
                    for label, panel in (("transcriptome", None), ("MCF10A_panel", enrolled)):
                        name = f"{label}_floor{floor}_seed{'AB'[control]}"
                        sections.setdefault(name, {}).setdefault(line, {})[ligand] = compare(
                            seed, held, panel, floor, control)
    summary = {}
    for name, by_line in sections.items():
        summary[name] = {}
        for line, conditions in by_line.items():
            # All parameter learning is performed on broad donor transcriptomes.
            # This choice also prevents any recipient-panel tuning on sparse genes.
            reference = sections[name.replace("MCF10A_panel", "transcriptome")]
            donors = [reference[other]["TGFB1"]["clock_mae"] for other in LINES if other != line]
            best = min(GRID, key=lambda h: np.mean([d[f"days_{h:g}"] for d in donors]))
            for stats in conditions.values():
                if stats["genes"]:
                    stats["held_line_half_days"] = best
                    stats["clock_mae"]["held_line_fit"] = stats["clock_mae"][f"days_{best:g}"]
        for ligand in LIGANDS:
            active = [conditions[ligand]["clock_mae"] for conditions in by_line.values() if conditions[ligand]["genes"]]
            if active:
                summary[name][ligand] = {m: float(np.mean([a[m] for a in active])) for m in active[0]}
    return {"sections": sections, "equal_line_mae": summary, "cells": cell_counts,
            "registration_sha256": hash_file(seed_path), "source_sha256": registration["sha256"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "score"))
    cli.add_argument("source_directory", type=Path)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--model-results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze_inputs(args.source_directory, args.frozen)
    elif args.output is not None:
        save(args.output, evaluate(args.source_directory, args.frozen, args.model_results))
    else:
        cli.error("Scoring requires --output")
