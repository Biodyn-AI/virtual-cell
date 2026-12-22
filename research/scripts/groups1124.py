"""One fixed reference per eligible file, with disjoint visible and held outputs."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scripts.groups1122 import HGNC, digest, mapping, prepare, select


FILES = [
    ("GSE144552", "_gene_count_matrix.", "", 24),
    ("GSE179057", "_count_RNA_", "", 30),
    ("GSE236521", "_rawcounts_", "", 48),
    ("GSE94099", "_Expression_matrix_counts_", "", 36),
    ("GSE77460", "_EMP-", "EMP", 18),
    ("GSE77460", "_iPrEC-", "iPrEC", 18),
]


def enroll(sources, roster):
    selected, sizes = set(), Counter()
    for study, pattern, suffix, size in roster:
        (file,) = [f for f in sources[study]["files"] if pattern in f["file"]]
        if file["file"] in selected:
            raise ValueError("Repeated source file")
        selected.add(file["file"])
        sizes[study] += size
        yield study + ("_" + suffix if suffix else ""), study, file, size
    if any(n != sources[k]["listed_samples"] for k, n in sizes.items()):
        raise ValueError("Study header counts disagree with registration")


def count_table(path, expected, lookup):
    sep = "," if path.name.endswith(".csv.gz") else "\t"
    # Check before pandas can rename a repeated column or fill an empty name.
    with gzip.open(path, "rt") as stream:
        samples = next(csv.reader(stream, delimiter=sep))[1:]
    if len(samples) != expected or len(set(samples)) != expected or not all(s.strip() for s in samples):
        raise ValueError("Invalid sample header")
    frame = pd.read_csv(path, sep=sep, dtype={0: str}, na_filter=False)
    if frame.shape[1] != expected + 1 or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Invalid table dimensions")
    try:
        values = frame.iloc[:, 1:].to_numpy(dtype=float)
    except ValueError:
        raise ValueError("Non-numeric count field") from None
    if not np.isfinite(values).all() or np.min(values) < 0:
        raise ValueError("Invalid count field")
    return select(frame.iloc[:, 0], values, lookup)


def build(reserve, work, folder):
    reference = work / "replication/hgnc_complete_set.txt"
    if digest(reference) != HGNC:
        raise ValueError("Dictionary mismatch")
    spec = json.loads(Path("results/mask1092_checkpoint.json").read_text())
    panel = spec["visible"] + spec["hidden"]
    with reference.open() as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        lookup = mapping(((r["symbol"], r["ensembl_gene_id"], r["entrez_id"]) for r in rows), panel)
    register = json.loads(Path("results/validation1106_sources.json").read_text())["rna"]["studies"]
    folder.mkdir(exist_ok=True, parents=True)
    records, checks = {}, {}
    for name, study, file, n in list(enroll(register, FILES)):
        source = reserve / "rna" / study / file["file"]
        if digest(source) != file["sha256"]:
            raise ValueError("Archive changed")
        try:
            genes, values = count_table(source, n, lookup)
            arrays = prepare(genes, values, panel)
        except ValueError as exc:
            checks[name] = dict(eligible=False, reason=str(exc))
            continue
        row = dict(program=study, groups=n, coverage=[int(np.isfinite(v).all(0).sum()) for v in arrays])
        for kind, array in zip(("input", "held"), arrays, strict=True):
            path = folder / f"{name}_{kind}.npy"
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            row[kind] = digest(path)
        records[name] = row
        checks[name] = dict(eligible=True, features=len(genes))
    (folder / "eligibility1124.json").write_text(json.dumps(checks, indent=2) + "\n")
    return records


if __name__ == "__main__":
    print(json.dumps(build(*map(Path, sys.argv[1:])), indent=2))
