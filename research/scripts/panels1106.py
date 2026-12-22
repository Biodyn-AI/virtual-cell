"""Audit identifiers, dimensions and experimental labels without parsing responses."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re
import sys
import unicodedata

import h5py


def coverage(features, panels):
    unique = {key for key, n in Counter(features).items() if n == 1 and key}
    counts = {name: len(unique.intersection(panels[name])) for name in ("visible", "hidden")}
    return dict(features=len(features), **counts, other_unique=len(unique) - sum(counts.values()))


def group_counts(groups):
    counts = Counter(key for key in groups if key and key != "NA")
    return dict(groups=len(counts), with_20_cells=sum(n >= 20 for n in counts.values()))


def match(columns, labels):
    # Some deposits label only the cells retained for analysis.
    available, labeled = set(columns), set(labels)
    if (len(available) != len(columns) or len(labeled) != len(labels)
            or "" in available or not labeled or not labeled <= available):
        raise ValueError("Duplicate, empty or unmatched barcode")
    return dict(matched=len(labeled), unused_columns=len(available - labeled), same_order=columns == labels)


def dense_index(path):
    # R's write.csv can leave out the column heading for gene identifiers.
    with gzip.open(path, "rb") as stream:
        columns = next(csv.reader([stream.readline().decode()]))
        genes = []
        for line in stream:
            if line.count(b",") != len(columns):
                raise ValueError("Unexpected width or quoted delimiter")
            genes.append(line.split(b",", 1)[0].strip(b'"').decode())
        return genes, columns


def sparse_index(folder, prefix):
    with gzip.open(folder / (prefix + "matrix.mtx.gz"), "rt") as stream:
        sizes = next(line for line in stream if not line.startswith("%")).split()
    with gzip.open(folder / (prefix + "features.tsv.gz"), "rt") as stream:
        features = list(csv.reader(stream, delimiter="\t"))
    with gzip.open(folder / (prefix + "barcodes.tsv.gz"), "rt") as stream:
        columns = [line.strip() for line in stream]
    if [len(features), len(columns)] != list(map(int, sizes[:2])):
        raise ValueError("Identifiers disagree with Matrix Market dimensions")
    # Cornell's custom reference includes synthetic lineage barcodes even under
    # Gene Expression. They could expose the group through normalization depth.
    genes = [row[1] for row in features if row[2] == "Gene Expression" and row[0].startswith("ENSG")]
    return genes, columns


def metadata(path, *fields):
    with gzip.open(path, "rt") as stream:
        return [tuple(row[key] for key in fields) for row in csv.DictReader(stream)]


def oulu(folder, panels):
    with gzip.open(next(folder.glob("*metadata.csv.gz")), "rt") as stream:
        reader = csv.reader(stream)
        if next(reader)[:2] != ["Treatment_group", "model"]:
            raise ValueError("Unknown metadata schema")
        rows = [row[:3] for row in reader]
    genes, columns = dense_index(next(folder.glob("*highqualitycells_rawcounts.csv.gz")))
    _, raw = sparse_index(folder, "GSE274905_")
    groups = {model: group_counts(g for _, g, m in rows if m == model)
              for model in sorted({m for _, _, m in rows})}
    return dict(filtered=match(columns, [row[0] for row in rows]), raw_columns=len(raw),
                panel=coverage(genes, panels), by_model=groups,
                pooled_design=group_counts(g for _, g, _ in rows))


def cornell(folder, panels):
    rows = metadata(next(folder.glob("*metadata.csv.gz")), "", "sample", "Barcodes", "hormone")
    libraries = {}
    for number in range(1, 4):
        name = f"endoc{number}"
        genes, columns = sparse_index(folder, f"GSE277402_ChemPerturb-Seq_Library_{number}.")
        subset = [row for row in rows if row[1] == name]
        labels = [row[0] for row in subset]
        libraries[name] = dict(panel=coverage(genes, panels),
                               cells=match([name + "fil_" + c for c in columns], labels),
                               treatments=group_counts(row[3] for row in subset))
    if sum(lib["cells"]["matched"] for lib in libraries.values()) != len(rows):
        raise ValueError("Unexpected library name")
    n_codes = len({(s, b) for _, s, b, _ in rows})
    return dict(libraries=libraries, pooled_design=group_counts(h for _, _, _, h in rows),
                library_codes=n_codes, library_code_treatments=len({r[1:] for r in rows}))


def crosswalk(samples, tags):
    # MULT-15's technical dictionary repeats the same name for four controls.
    # Match the multiplicity to the numbered samples without pooling any cells.
    def clean(label):
        return re.sub(r"\s+_", "_", unicodedata.normalize("NFKC", label))

    kept = [s for s in samples if s != "unknown"]
    keys = set(kept)
    if "CONTROL_CD3" in tags:
        normalized = [re.sub(r"^CONTROL_CD3_[1-4]$", "CONTROL_CD3", clean(s)) for s in keys]
    else:
        normalized = [clean(s) for s in keys]
    if Counter(normalized) != Counter(map(clean, tags)):
        raise ValueError("Unresolved technical label or replicate count")
    return dict(**group_counts(kept), controls=sum(s.startswith("CONTROL_") for s in keys),
                excluded_cells=len(samples) - len(kept))


def dspin(folder, panels):
    blocks = {}
    for block in ("MULT-15", "MULT-19"):
        prefix = f"GSE327727_{block}_"
        genes, columns = sparse_index(folder, prefix)
        rows = metadata(folder / (prefix + "metadata.csv.gz"), "cell_barcode", "sample_id")
        tag_rows = [key for key, in metadata(folder / (prefix + "tags_info.csv.gz"), "sample_id")]
        tags = set(tag_rows)
        samples = [s for _, s in rows]
        blocks[block] = dict(panel=coverage(genes, panels), cells=match(columns, [c for c, _ in rows]),
                             samples=group_counts(samples), tag_names=len(tags),
                             reconciled=crosswalk(samples, tag_rows),
                             exact_tag_match=group_counts(s for s in samples if s in tags),
                             samples_without_tag=len(set(samples) - tags), tags_without_sample=len(tags - set(samples)))
    return blocks


def cellarity(folder, panels):
    with h5py.File(next(folder.glob("*.h5ad")), "r") as f:
        shape = f["X"].shape
        genes = f["var/_index"].asstr()[:].tolist()
        if f["layers/counts"].shape != shape or len(genes) != shape[1]:
            raise ValueError("Pseudobulk shape mismatch")
        distinct = {}
        for key in ("compound_name", "cell_id", "dose_uM", "timepoint_hr", "plate", "replicate"):
            field = f["obs"][key]
            values = field["codes"][:] if isinstance(field, h5py.Group) else field[:]
            if len(values) != shape[0]:
                raise ValueError("Pseudobulk metadata length mismatch")
            distinct[key] = len(set(values) - {-1})
        return dict(profiles=shape[0], panel=coverage(genes, panels), distinct=distinct)


if __name__ == "__main__":
    checkpoint = Path(__file__).resolve().parents[1] / "results/mask1092_checkpoint.json"
    panels = json.loads(checkpoint.read_text())
    root = Path(sys.argv[1]) / "rna"
    studies = {"GSE274905": oulu, "GSE277402": cornell, "GSE327727": dspin, "GSE306429": cellarity}
    print(json.dumps({s: inspect(root / s, panels) for s, inspect in studies.items()}, indent=2))
