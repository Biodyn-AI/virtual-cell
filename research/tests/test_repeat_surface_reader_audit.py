"""Synthetic-only tests for the independent PBMC protein reader."""
import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_surface_reader_audit import audit_sample, feature_index, audit

LABELS = ("CD3-1 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT DNAM_1_CD226 PD1_CD279 "
          "CD103 CD107a CD155 ICOSL_CD275 CD40L_CD154 CD278 CD196 CD185 BDCA1_CD1c "
          "CD4-1 CD8 CD14 CD19 CD56-1 CD45RA HLA-DR").split()


def fixture(root, site, sample):
    source = root/"sources"
    source.mkdir()
    rng = np.random.default_rng(42)
    cells = np.array([f"cell-{i}" for i in range(906)])
    target = rng.integers(0, 3, size=(len(cells), 27))
    target[0:2] = 0
    target[2:6, :20] = 0
    target[2:6, 20:] = 32
    target[6:, 0] = 3
    # The first column is a homonymous RNA feature. Shuffle the antibody rows.
    order = rng.permutation(27)
    counts = np.column_stack((target.sum(1), target[:, order]))
    markers = ["CD4"]+[LABELS[i] for i in order]
    types = ["Gene Expression"]+["Antibody Capture"]*27
    col, row = np.nonzero(counts)
    values = counts[col, row]
    # Duplicate sparse entries must add, even when counts are unsorted.
    values[-1] -= 1
    col = np.append(col, col[-1])
    row = np.append(row, row[-1])
    values = np.append(values, 1)
    if site == "Novartis":
        import h5py
        path = source/f"GSE345981_{sample}_filtered_feature_bc_matrix.h5"
        with h5py.File(path, "w") as store:
            matrix = store.create_group("matrix")
            matrix["barcodes"] = cells.astype("S")
            matrix["shape"] = counts.shape[::-1]
            matrix["indices"] = row
            matrix["indptr"] = np.r_[0, np.bincount(col, minlength=len(cells)).cumsum()]
            matrix["data"] = values
            matrix["features/id"] = np.array(markers, dtype="S")
            matrix["features/feature_type"] = np.array(types, dtype="S")
    else:
        with gzip.open(source/f"{sample}_features.tsv.gz", "wt") as stream:
            for name, kind in zip(markers, types):
                stream.write(f"{name}\tignored\t{kind}\n")
        with gzip.open(source/f"{sample}_barcodes.tsv.gz", "wt") as stream:
            stream.writelines(k+"\n" for k in cells)
        with gzip.open(source/f"{sample}_matrix.mtx.gz", "wt") as stream:
            stream.write("%%MatrixMarket matrix coordinate integer general\n% synthetic\n")
            stream.write(f"28 906 {len(row)}\n")
            for i in rng.permutation(len(row)):
                stream.write(f"{row[i]+1} {col[i]+1} {values[i]}\n")
    order = sorted(range(6,906), key=lambda k:hashlib.sha256(
        f"surface-v1/{sample}/{cells[k]}".encode()).digest())
    refs, query = order[:128], order[128:896]
    for folder in ("calibration", "outcomes"):
        (root/folder).mkdir()
    name = f"{site}-{sample}.npz"
    np.savez(root/"calibration"/name, ids=cells[query], reference_ids=cells[refs],
             x=target[refs,:20], query=target[query,:20], y=target[refs,20:],
             total=len(cells), eligible=len(order))
    np.savez(root/"outcomes"/name, ids=cells[query], y=target[query,20:])


@pytest.mark.parametrize("site", ["Novartis", "FredHutch"])
def test_independent_split_and_counts(tmp_path, site, monkeypatch):
    # Force column and coordinate boundaries in the middle of read blocks.
    monkeypatch.setattr("repeat_surface_reader_audit.H5_BLOCK_ENTRIES", 799)
    monkeypatch.setattr("repeat_surface_reader_audit.MTX_BLOCK_BYTES", 4001)
    fixture(tmp_path, site, "test-1")
    report = audit_sample(tmp_path, site, "test-1")
    assert report["eligible"] == 900
    assert report["query_counts"] == 768*7
    assert report["reference_counts"] == 128*27
    assert report["markers"]["CD4"] == "CD4-1"
    path = tmp_path/"outcomes"/f"{site}-test-1.npz"
    with np.load(path) as old:
        labels = dict(old)
    labels["y"][0,0] += 1
    np.savez(path, **labels)
    with pytest.raises(AssertionError):
        audit_sample(tmp_path, site, "test-1")


def test_alias_and_canonical_both_present_are_ambiguous():
    with pytest.raises(ValueError, match="CD4"):
        feature_index(LABELS+["CD4"])


def test_missing_seal_prevents_access_to_sources(tmp_path):
    with pytest.raises(FileNotFoundError, match="issued"):
        audit(tmp_path)


def test_reordered_reference_barcodes_are_detected(tmp_path):
    fixture(tmp_path, "FredHutch", "example")
    path = tmp_path/"calibration"/"FredHutch-example.npz"
    with np.load(path) as old:
        recorded = dict(old)
    recorded["reference_ids"] = recorded["reference_ids"][::-1]
    np.savez(path, **recorded)
    with pytest.raises(AssertionError):
        audit_sample(tmp_path, "FredHutch", "example")
