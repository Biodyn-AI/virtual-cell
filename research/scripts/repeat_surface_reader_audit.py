"""Rebuild both sealed surface-protein panels without scipy.sparse or the study reader."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

H5_BLOCK_ENTRIES = 1_000_000
MTX_BLOCK_BYTES = 4 << 20

# Ordered by the published input and target panels. Match exact antibody IDs only.
PANEL = (
    "CD3|CD3-1 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT CD226|DNAM_1_CD226 "
    "CD279|PD1_CD279 CD103 CD107a CD155 CD275|CD275-1|ICOSL|ICOSL_CD275 "
    "CD154|CD40L|CD40L_CD154 ICOS|CD278 CCR6|CD196 CXCR5|CD185 CD1c|BDCA1|BDCA1_CD1c "
    "CD4|CD4-1 CD8 CD14 CD19 CD56|CD56-1 CD45RA HLA-DR"
).split()


def feature_index(labels):
    slots = np.full(len(labels), -1, dtype=int)
    identities = {}
    for column, group in enumerate(PANEL):
        names = group.split("|")
        matches = [i for i, label in enumerate(labels) if label in names]
        if len(matches) != 1:
            raise ValueError(f"{names[0]} matched {len(matches)} antibody features")
        row = matches[0]
        slots[row] = column
        identities[names[0]] = labels[row]
    return slots, identities


def read_h5(path):
    import h5py
    with h5py.File(path) as source:
        matrix = source["matrix"]
        codes = matrix["barcodes"].asstr()[:].tolist()
        names = matrix["features/id"].asstr()[:]
        proteins = matrix["features/feature_type"].asstr()[:] == "Antibody Capture"
        slots, labels = feature_index([name if protein else "" for name, protein in
                                       zip(names, proteins, strict=True)])
        np.testing.assert_array_equal(matrix["shape"][:], [len(slots), len(codes)])
        ptr = matrix["indptr"][:].astype(np.int64)
        if (len(ptr) != len(codes)+1 or ptr[0] != 0 or np.any(np.diff(ptr) < 0)
                or ptr[-1] != len(matrix["indices"]) or ptr[-1] != len(matrix["data"])):
            raise ValueError("Invalid column pointers")
        counts = np.zeros((len(codes), len(PANEL)), dtype=np.int64)
        for start in range(0, ptr[-1], H5_BLOCK_ENTRIES):
            part = slice(start, start+H5_BLOCK_ENTRIES)
            rows = matrix["indices"][part]
            if rows.min() < 0 or rows.max() >= len(slots):
                raise ValueError("Invalid feature coordinate")
            columns = slots[rows]
            used = np.flatnonzero(columns >= 0)
            # Binary search over column ends handles empty cells and chunk boundaries.
            cells = np.searchsorted(ptr[1:], start+used, side="right")
            values = matrix["data"][part][used]
            if np.any(values < 0) or not np.array_equal(values, values.astype(np.int64)):
                raise ValueError("Invalid antibody counts")
            np.add.at(counts, (cells, columns[used]), values.astype(np.int64))
    return codes, labels, counts


def read_mtx(folder, sample):
    with gzip.open(folder/f"{sample}_barcodes.tsv.gz", "rt") as stream:
        codes = [line.rstrip().partition("\t")[0] for line in stream]
    with gzip.open(folder/f"{sample}_features.tsv.gz", "rt") as stream:
        names = [fields[0] if fields[-1] == "Antibody Capture" else ""
                 for fields in (line.rstrip().split("\t") for line in stream)]
    slots, labels = feature_index(names)
    counts = np.zeros((len(codes), len(PANEL)), dtype=np.int64)
    with gzip.open(folder/f"{sample}_matrix.mtx.gz", "rb") as stream:
        header = stream.readline().lower().split()
        if header[:3] != [b"%%matrixmarket", b"matrix", b"coordinate"] or header[-1] != b"general":
            raise ValueError("Expected general coordinate Matrix Market")
        size = next(line for line in stream if not line.startswith(b"%"))
        features, cells, remaining = map(int, size.split())
        if (features, cells) != (len(slots), len(codes)):
            raise ValueError("Inconsistent matrix dimensions")
        while chunk := stream.read(MTX_BLOCK_BYTES):
            # Complete the last coordinate before decoding the next compressed block.
            chunk += stream.readline()
            array = np.fromstring(chunk, dtype=float, sep=" ").reshape(-1, 3)
            entries = array.astype(np.int64)
            if not np.array_equal(entries, array):
                raise ValueError("Non-integer coordinate or count")
            row, col, values = entries.T
            if (row.min() < 1 or row.max() > features or col.min() < 1 or col.max() > cells
                    or values.min() < 0):
                raise ValueError("Invalid matrix coordinate or count")
            columns = slots[row-1]
            keep = columns >= 0
            np.add.at(counts, (col[keep]-1, columns[keep]), values[keep])
            remaining -= len(entries)
    if remaining:
        raise ValueError("Wrong number of stored entries")
    return codes, labels, counts


def audit_sample(root, site, sample):
    raw = root/"sources"
    if site == "Novartis":
        codes, labels, counts = read_h5(raw/f"GSE345981_{sample}_filtered_feature_bc_matrix.h5")
    elif site == "FredHutch":
        codes, labels, counts = read_mtx(raw, sample)
    else:
        raise ValueError(site)
    if len(set(codes)) != len(codes):
        raise ValueError("Repeated barcode")
    available = np.flatnonzero(counts[:, :20].any(axis=1))
    digests = [hashlib.sha256("/".join(("surface-v1", sample, codes[i])).encode()).hexdigest()
               for i in available]
    selected = available[np.argsort(digests)[:896]]
    if len(selected) != 896:
        raise ValueError("Incomplete primary panel")
    refs, query = selected[:128], selected[128:]
    ids = np.asarray(codes)
    name = f"{site}-{sample}.npz"
    with np.load(root/"calibration"/name) as inputs, np.load(root/"outcomes"/name) as target:
        check = np.testing.assert_array_equal
        check(inputs["total"], len(ids))
        check(inputs["eligible"], len(available))
        check(inputs["reference_ids"], ids[refs])
        check(inputs["ids"], ids[query])
        check(target["ids"], ids[query])
        check(inputs["x"], counts[refs, :20])
        check(inputs["y"], counts[refs, 20:])
        check(inputs["query"], counts[query, :20])
        check(target["y"], counts[query, 20:])
    return dict(total=len(codes), eligible=len(available), markers=labels, reference_counts=128*27,
                query_input_counts=768*20, query_counts=768*7,
                ids_sha256=hashlib.sha256("\n".join(ids[selected]).encode()).hexdigest(),
                values_sha256=hashlib.sha256(counts[selected].astype("<i8").tobytes()).hexdigest())


def audit(root):
    stages = {}
    for stage in ("issued", "cohorts"):
        expected = json.loads((root/f"{stage}.json").read_bytes())["release"]
        if hashlib.sha256((root/f"{stage}.sha256").read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unverified {stage} manifest")
        stages[stage] = expected
    files = sorted(path.name for path in (root/"calibration").glob("*.npz"))
    if files != sorted(path.name for path in (root/"outcomes").glob("*.npz")):
        raise ValueError("Expected every query outcome file after scoring")
    reports = {}
    for site, count in (("Novartis", 16), ("FredHutch", 11)):
        names = [Path(f).stem for f in files if f.startswith(site+"-")]
        if len(names) != count:
            raise ValueError(f"Incomplete cohort for {site}")
        for name in names:
            reports[name] = audit_sample(root, site, name.removeprefix(site+"-"))
            print("Verified", name, flush=True)
    return dict(manifests=stages, samples=reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = audit(args.root)
    if args.output.exists():
        np.testing.assert_equal(report, json.loads(args.output.read_bytes()))
    else:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
