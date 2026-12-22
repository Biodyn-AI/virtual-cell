"""Build a lossless TAR of the eligible GSE271853 raw RNA columns, one cohort per member."""
import argparse
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile

import numpy as np


def tar_bytes(archive, name, payload):
    entry = tarfile.TarInfo(name)
    entry.size = len(payload)
    archive.addfile(entry, io.BytesIO(payload))


@contextmanager
def complete_archive(destination):
    # A remote reader may start as soon as the named archive becomes available.
    # Publish only after TAR has written its final member and end markers.
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        pending = Path(staging) / "cohorts.tar"
        with tarfile.open(pending, "w") as archive:
            yield archive
        pending.replace(destination)


def verified_singlets(cell_ids, sample, replicate, doublet_finder):
    expected = np.asarray([cell.split("_", 1)[1] for cell in cell_ids], dtype=object)
    if not np.array_equal(sample, expected) or not np.array_equal(replicate, expected):
        raise ValueError("Study sample and replicate fields disagree with RNA barcodes")
    singlets = doublet_finder == "Singlet"
    if sum(s and name.startswith("I_") for s, name in zip(singlets, expected, strict=True)) != 55216:
        raise ValueError("CRISPRi RNA singlets differ from the study total")
    return singlets


def pack(counts, cell_ids, recorded_depths, progenitors, calls_path, whitelist_path, output, receipt):
    from ucla_npc_rds import strings

    genes, columns = (strings(axis) for axis in counts["Dimnames"].value)
    if tuple(counts["Dim"].value) != (len(genes), len(columns)) or columns != cell_ids:
        raise ValueError("Original RNA and Seurat metadata axes differ")
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicated barcode across the original RNA axis")
    idx, ptr, umi = (counts[key].value for key in ("i", "p", "x"))
    if len(ptr) != len(columns) + 1 or ptr[0] or ptr[-1] != len(umi) or len(idx) != len(umi):
        raise ValueError("Original RNA CSC pointers do not match the declared cell axis")
    with open(calls_path, newline="") as source:
        calls = {}
        for row in csv.DictReader(source, delimiter="\t"):
            if row["cell"] in calls:
                raise ValueError("More than one guide call for a cell")
            calls[row["cell"]] = row
    with gzip.open(whitelist_path, "rt", newline="") as source:
        design = list(csv.DictReader(source, delimiter=" "))
    controls = {r["Gene"] for r in design if re.fullmatch(r"(NTC|random)\d+", r["Gene"])}
    excluded = sorted({r["Gene"] for r in design} - controls)
    groups = [f"REP{i}" for i in range(1, 7)]
    targets = ["TCF7L2", "TP53"]
    selected = {(g, t): [] for g in groups for t in ["control", *targets]}
    guide_counts, all_targets = {}, {}
    for col, (cell, keep) in enumerate(zip(columns, progenitors, strict=True)):
        hit = re.fullmatch(r"[^_]+_I_(REP[1-6])_M5_Reg", cell)
        if not hit or not keep or cell not in calls:
            continue
        row = calls[cell]
        group, target = hit.group(1), row["target"]
        guide_counts[row["guide"]] = guide_counts.get(row["guide"], 0) + 1
        all_targets[target] = all_targets.get(target, 0) + 1
        if (group, target) in selected:
            selected[group, target].append(col)
    if len(excluded) != 26 or sum(all_targets.values()) != 23672 or all_targets.get("control") != 3163:
        raise ValueError("Reconstructed cohort differs from the study's exact post-QC totals")
    manifest = dict(genes=genes, groups=groups, targets=targets, excluded_targets=excluded)
    with complete_archive(output) as archive:
        tar_bytes(archive, "manifest.json", json.dumps(manifest).encode())
        for (group, target), positions in selected.items():
            slices = [slice(ptr[c], ptr[c+1]) for c in positions]
            pointers = np.cumsum([0, *(s.stop - s.start for s in slices)], dtype=np.int64)
            rows = np.concatenate([idx[s] for s in slices]).astype(np.int32)
            values = np.concatenate([umi[s] for s in slices])
            compact = values.astype(np.int32)
            if np.any(values != compact) or np.any(compact < 0):
                raise ValueError("Lossless integer conversion failed on the original UMI matrix")
            member = io.BytesIO()
            np.savez_compressed(member, p=pointers, i=rows, x=compact,
                                cell_ids=np.asarray([columns[c] for c in positions]),
                                depth=np.asarray(recorded_depths[positions], dtype=np.float64))
            tar_bytes(archive, f"{group}/{target}.npz", member.getvalue())
    detail = dict(group_kind="separately treated post-induction culture well",
                  source_assay="RNA@counts", source_shape=[len(genes), len(columns)],
                  population="All released CRISPRi neural-progenitor singlets; cycling and noncycling pooled",
                  raw_nnz=int(ptr[-1]), cells_per_target=all_targets, cells_per_guide=guide_counts,
                  source_barcodes_sha256=hashlib.sha256(("\n".join(columns) + "\n").encode()).hexdigest(),
                  control_labels_on_whitelist=sorted(controls),
                  contributing_control_labels=sorted(controls & guide_counts.keys()),
                  excluded_targets=excluded, study="GSE271853",
                  counts={g: {t: len(selected[g, t]) for t in ["control", *targets]} for g in groups})
    receipt.write_text(json.dumps(detail, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    from ucla_npc_rds import annotations, read_assay_and_cells

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("xdr", "calls", "whitelist", "output", "receipt"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with args.xdr.open("rb") as source:
        counts, cell_ids, metadata = read_assay_and_cells(source)
        depths = annotations(metadata["nCount_RNA"])
        # The GEO samples are neural progenitors. The deposit encodes Seurat
        # clusters but does not expose named cycling/noncycling subtype labels.
        progenitors = verified_singlets(cell_ids, annotations(metadata["sample"]),
            annotations(metadata["replicate"]), annotations(metadata["doublet_finder"]))
        pack(counts, cell_ids, depths, progenitors, args.calls, args.whitelist, args.output, args.receipt)
