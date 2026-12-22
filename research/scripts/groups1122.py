"""Build separate, fixed bulk RNA panels from registered human archives."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256, file_digest
import json
from pathlib import Path
import re
import sys
import tarfile

import numpy as np
from openpyxl import load_workbook
import pandas as pd

from scripts.learn1113 import normalize


HGNC = "fc4222387a3a348f28f535ceb61155ac4924812ce980af51b7a36c9db09a2165"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def mapping(entries, panel=()):
    candidates = defaultdict(set)
    for symbol, ensembl, entrez in entries:
        for ident in (symbol, ensembl, entrez):
            if ident and symbol:
                candidates[ident].add(symbol)
    # The frozen panel predates the dictionary. Exact historical symbols still count.
    for key in panel:
        candidates[key].add(key)
    return {k: next(iter(v)) for k, v in candidates.items() if len(v) == 1}


def unique_rows(ids, lookup):
    mapped = [lookup.get(re.sub(r"^((?:ENSG)?\d+)\.\d+$", r"\1", str(key))) for key in ids]
    counts = Counter(mapped)
    return {symbol: i for i, symbol in enumerate(mapped) if symbol and counts[symbol] == 1}


def profiles(records, lookup):
    cells = set()
    columns = []
    for name, ids, values in records:
        if not name or name in cells:
            raise ValueError("Duplicate column")
        cells.add(name)
        index = unique_rows(ids, lookup)
        column = np.asarray(values, dtype=float)
        if len(column) != len(ids) or not np.isfinite(column).all() or column.min() < 0:
            raise ValueError("Invalid column")
        columns.append(pd.Series(column[list(index.values())], index=list(index)))
    common = pd.concat(columns, join="inner", axis=1).sort_index()
    return common.index.tolist(), common.to_numpy().T


def mcf10a(path, lookup):
    def records():
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith("_counts.txt.gz"):
                    raise ValueError("Unexpected MCF10A file")
                with archive.extractfile(member) as f:
                    table = pd.read_csv(
                        f, compression="gzip", sep="\t", header=None, na_filter=False, dtype={0: str}
                    )
                if table.shape[1] != 2:
                    raise ValueError("Unexpected MCF10A shape")
                yield member.name.split("_")[0], table[0], table[1]

    return profiles(records(), lookup)


def select(ids, matrix, lookup):
    index = unique_rows(ids, lookup)
    return list(index), matrix[list(index.values())].T


def ags(path, lookup):
    with gzip.open(path, "rt") as f:
        names = next(csv.reader(f, delimiter="\t"))[1:]
        if len(set(names)) != 96:
            raise ValueError("Duplicate columns")
    table = pd.read_csv(path, sep="\t", na_filter=False)
    return select(table.iloc[:, 0], table.iloc[:, 1:].to_numpy(dtype=float), lookup)


def cardiac(path, lookup):
    book = load_workbook(path, read_only=True, data_only=True)
    sheet = book.active
    sheet.reset_dimensions()
    rows = sheet.values
    header = next(rows)
    columns = [i for i, k in enumerate(header) if k not in ("gene_id", "gene_symbol", "gene_biotype")]
    if len(columns) != 468 or len(set(header[i] for i in columns)) != 468:
        raise ValueError("Cardiac header")
    gene = header.index("gene_id")
    ids = []
    matrix = []
    for row in rows:
        if len(row) != len(header):
            raise ValueError("Ragged cardiac row")
        ids.append(row[gene])
        matrix.append(np.asarray([row[i] for i in columns], dtype=float))
    book.close()
    return select(ids, np.vstack(matrix), lookup)


def prepare(genes, values, panel, minimum=256):
    if len(values) < 10 or len(genes) != len(set(genes)) or len(set(panel)) != len(panel):
        raise ValueError("Insufficient profiles or nonunique symbols")
    if len({sha256(np.ascontiguousarray(row)).digest() for row in values}) != len(values):
        raise ValueError("Duplicate retained count profile")
    x, y = np.hsplit(normalize(values, genes, panel, np.zeros(len(values), dtype=int)), 2)
    if min(np.isfinite(v).all(axis=0).sum() for v in (x, y)) < minimum:
        raise ValueError("Insufficient measured panel support")
    return x, y


def build(reserve, work, output=None):
    if output is None:
        output = work / "bulk"
    output.mkdir(exist_ok=True, parents=True)
    reference = work / "replication/hgnc_complete_set.txt"
    if digest(reference) != HGNC:
        raise ValueError("HGNC digest")
    mask = json.loads(Path("results/mask1092_checkpoint.json").read_text())
    panel = mask["visible"] + mask["hidden"]
    with reference.open() as f:
        lookup = mapping(
            (
                (r["symbol"], r["ensembl_gene_id"], r["entrez_id"])
                for r in csv.DictReader(f, delimiter="\t")
            ),
            panel,
        )
    inventory = json.loads(Path("results/validation1106_sources.json").read_text())["rna"]["studies"]
    reports = {}
    for accession, name, part, reader in [
        ("GSE276310", "AGS", "gene_counts_", ags),
        ("GSE220051", "MCF10A", "_RAW.tar", mcf10a),
        ("GSE314310", "cardiac", "_RSEM_", cardiac),
    ]:
        (entry,) = [f for f in inventory[accession]["files"] if part in f["file"]]
        path = reserve / "rna" / accession / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError("Archive changed")
        print(name, "reading", file=sys.stderr, flush=True)
        try:
            genes, values = reader(path, lookup)
            if values.shape != (inventory[accession]["listed_samples"], len(genes)):
                raise ValueError("Study shape")
            split = prepare(genes, values, panel)
        except ValueError as exc:
            print(name, "ineligible", str(exc), file=sys.stderr, flush=True)
            continue
        row = dict(
            program=accession,
            groups=len(values),
            coverage=[int(np.isfinite(v).all(0).sum()) for v in split],
        )
        for kind, samples in zip(("input", "held"), split, strict=True):
            dest = output / f"{name}_{kind}.npy"
            with dest.open("xb") as f:
                np.save(f, samples, allow_pickle=False)
            row[kind] = digest(dest)
        reports[name] = row
        print(name, "eligible", row["groups"], row["coverage"], len(genes), file=sys.stderr, flush=True)
    return reports


if __name__ == "__main__":
    print(json.dumps(build(*map(Path, sys.argv[1:])), indent=2))
