"""Form well-matched UCLA RNA contrasts from the lossless raw-cell archive.

The archive is a TAR stream with a JSON manifest followed by per-cohort CSC
arrays. Reading one cohort at a time also supports a remote with limited disk.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def summarize_cells(cells, n_genes):
    row, ptr, umi, depths = (np.asarray(cells[key]) for key in ("i", "p", "x", "depth"))
    if (row.dtype.kind not in "iu" or ptr.dtype.kind not in "iu" or len(ptr) != len(depths) + 1
            or ptr[0] != 0 or ptr[-1] != len(row) or len(row) != len(umi)
            or np.any(ptr[1:] < ptr[:-1]) or np.any(row < 0) or np.any(row >= n_genes)):
        raise ValueError("Invalid CSC axes or column pointers")
    if np.any(~np.isfinite(umi)) or np.any(umi < 0) or np.any(umi != np.floor(umi)):
        raise ValueError("Expected nonnegative integer UMI counts")
    totals = np.zeros(n_genes, dtype="float64")
    used = 0
    for begin, end, recorded_depth in zip(ptr, ptr[1:], depths):
        indices, values = row[begin:end], umi[begin:end]
        if np.any(indices[1:] <= indices[:-1]):
            raise ValueError("Sparse gene rows must be sorted and unique in each cell")
        # Validate the denominator independently against the study's nCount_RNA.
        depth = values.sum(dtype="float64")
        if depth != recorded_depth:
            raise ValueError("Raw RNA column sum differs from deposited RNA depth")
        if depth:
            totals[indices] += np.log1p(53912.0 * values / depth)
            used += 1
    return (totals / used if used else np.full(n_genes, np.nan)), used


def observe(stream, destination):
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        first = archive.next()
        if first is None or first.name != "manifest.json":
            raise ValueError("Missing first-member cohort manifest")
        manifest = json.load(archive.extractfile(first))
        groups, targets, genes = (manifest[key] for key in ("groups", "targets", "genes"))
        if targets != ["TCF7L2", "TP53"] or len(set(groups)) != len(groups):
            raise ValueError("Unexpected target or group axis")
        averages = np.empty((len(groups), 3, len(genes)), dtype="float64")
        sizes = np.zeros((len(groups), 3), dtype="int64")
        seen = set()
        for g, group in enumerate(groups):
            for c, cohort in enumerate(["control", *targets]):
                expected = f"{group}/{cohort}.npz"
                piece = archive.next()
                if piece is None or piece.name != expected:
                    raise ValueError(f"Missing ordered cohort {expected}")
                with np.load(io.BytesIO(archive.extractfile(piece).read()), allow_pickle=False) as batch:
                    if "cell_ids" in batch:
                        ids = batch["cell_ids"].tolist()
                        if (len(ids) != len(batch["depth"]) or len(set(ids)) != len(ids)
                                or any(not name.endswith(f"_I_{group}_M5_Reg") for name in ids)
                                or seen.intersection(ids)):
                            raise ValueError(f"Duplicated or mismatched cell barcode in {expected}")
                        seen.update(ids)
                    averages[g, c], sizes[g, c] = summarize_cells(batch, len(genes))
        if archive.next() is not None:
            raise ValueError("Unexpected extra archive member")
    np.savez_compressed(destination, genes=np.asarray(genes), groups=np.asarray(groups),
                        targets=np.asarray(targets), excluded_targets=np.asarray(manifest["excluded_targets"]),
                        observed=averages[:, 1:] - averages[:, :1], n_controls=sizes[:, 0],
                        n_treated=sizes[:, 1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="cohort TAR or - for standard input")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.archive == "-":
        observe(sys.stdin.buffer, args.output)
    else:
        with open(args.archive, "rb") as source:
            observe(source, args.output)
