"""Reconstruct pulse-chase counts, masking the four-hour test genes at the source."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest

NAMES = ("sl", "su", "ul", "uu")
UTRECHT = (
    "labeled_splicedUMI",
    "unlabeled_splicedUMI",
    "labeled_unsplicedUMI",
    "unlabeled_unsplicedUMI",
)
BOSTON = ("sl_TC", "sn_TC", "ul_TC", "un_TC")


def gene_id(raw):
    match = re.fullmatch(r"(ENSG\d{11})(?:\.\d+)?", str(raw))
    return match[1] if match else None


def calibration_gene(raw):
    stable = gene_id(raw)
    if stable is None:
        raise ValueError("Invalid human Ensembl identifier")
    return int.from_bytes(hashlib.sha256(stable.encode()).digest()[:4], "big") % 5 == 0


def count_values(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or np.any(values % 1):
        raise ValueError("The original UMI count must be a nonnegative integer")
    return values.astype(np.int64)


def project_utrecht_layer(path, metadata, condition, allowed):
    cells = metadata[metadata.condition == condition]
    if cells.empty or cells.index.duplicated().any():
        raise ValueError("No unique source cell identifiers for the requested clock")
    plates = sorted(cells.plate.unique())
    chunks = []
    for frame in pd.read_csv(
        path, usecols=["Gene_Id", *cells.index], dtype=str, chunksize=512
    ):
        ids = frame.Gene_Id.map(gene_id)
        keep = ids.notna() if allowed is None else ids.isin(allowed)
        if not keep.any():
            continue
        # Select genes and physical collection columns before conversion to counts.
        values = count_values(frame.loc[keep, cells.index].to_numpy())
        sums = {p: values[:, cells.plate.eq(p).to_numpy()].sum(axis=1) for p in plates}
        chunks.append(pd.DataFrame(sums, index=ids[keep]))
    joined = pd.concat(chunks)
    return joined.loc[~joined.index.duplicated(keep=False)]


def metadata(root):
    path = root / "GSE128365_SupplementaryData_RPE1_metadata.csv.gz"
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = {r[0]: r[1:] for r in reader if r[0] in ("Plate_Id", "Condition_Id")}
    if header[0] != "Cell_Id" or len(set(header)) != len(header):
        raise ValueError("Different Utrecht physical cell registry")
    return pd.DataFrame(
        {"plate": rows["Plate_Id"], "condition": rows["Condition_Id"]}, index=header[1:]
    )


def boston_counts(handle, layer, selected, groups):
    block = handle["layers"][layer]
    select = np.asarray(selected, bool)
    pointers = block["indptr"][:]
    if tuple(block.attrs["shape"]) != (len(groups), len(select)):
        raise ValueError("Sparse dimensions do not match the recorded cells and genes")
    total = np.zeros((len(select), 2), dtype=np.int64)
    # Small contiguous index blocks keep remote memory bounded. For four-hour data
    # request only the values belonging to the authorized genes.
    for start in range(0, int(pointers[-1]), 4096):
        stop = min(int(pointers[-1]), start + 4096)
        genes = block["indices"][start:stop]
        kept = np.flatnonzero(select[genes])
        if not len(kept):
            continue
        positions = start + kept
        raw = (
            block["data"][start:stop]
            if len(kept) == stop - start
            else block["data"][positions]
        )
        values = count_values(raw)
        cells = np.searchsorted(pointers, positions, side="right") - 1
        np.add.at(total, (genes[kept], groups[cells]), values)
    return total


def project(root, site, hour, allowed, layers):
    if hour == 4 and allowed is None:
        raise ValueError("A four-hour projection needs an explicit authorized gene set")
    matrices = {}
    if site == "Utrecht":
        meta = metadata(root)
        for key in layers:
            path = root / (
                "GSE128365_SupplementaryData_RPE1_"
                + UTRECHT[NAMES.index(key)]
                + ".csv.gz"
            )
            matrices[key] = project_utrecht_layer(
                path, meta, "Chase_" + str(hour * 60), allowed
            )
    elif site == "Boston":
        gsm = {0: "GSM6107890", 2: "GSM6107891", 4: "GSM6107892"}[hour]
        path = root / (gsm + "_JL_011_processed_data_adata_" + str(hour) + "h.h5ad")
        with h5py.File(path) as h:
            ids = pd.Index([gene_id(s.decode()) for s in h["var/gene_id"][:]])
            eligible = ids.notna() & ~ids.duplicated(keep=False)
            if allowed is not None:
                eligible &= ids.isin(allowed)
            bars = h["obs"][h["obs"].attrs["_index"]][:]
            groups = np.array([hashlib.sha256(bytes(b)).digest()[0] % 2 for b in bars])
            for key in layers:
                values = boston_counts(h, BOSTON[NAMES.index(key)], eligible, groups)
                matrices[key] = pd.DataFrame(
                    values[eligible],
                    index=ids[eligible],
                    columns=["cell_half_0", "cell_half_1"],
                )
    else:
        raise ValueError("Unknown source laboratory")
    # An absent source feature contributes no observed molecules. A zero
    # denominator remains missing when the labeled fraction is calculated.
    return pd.concat(matrices, axis=1).fillna(0).astype(np.int64)


def verify_originals(root):
    files = [
        root / ("GSE128365_SupplementaryData_RPE1_" + s + ".csv.gz")
        for s in ("metadata", *UTRECHT)
    ]
    files.extend(
        root / (g + "_JL_011_processed_data_adata_" + str(t) + "h.h5ad.gz")
        for g, t in (("GSM6107890", 0), ("GSM6107891", 2), ("GSM6107892", 4))
    )
    output = {}
    for f in files:
        receipt = json.loads(f.with_name(f.name + ".receipt.json").read_text())
        if digest(f) != receipt["sha256"] or f.stat().st_size != receipt["bytes"]:
            raise ValueError("Changed original acquisition")
        output[f.name] = receipt
        if f.name.endswith(".h5ad.gz"):
            plain = f.with_suffix("")
            with gzip.open(f, "rb") as stream:
                unpacked = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest(plain) != unpacked:
                raise ValueError(
                    "HDF5 source differs from the original compressed file"
                )
            output[f.name] = {**receipt, "uncompressed_sha256": unpacked}
    return output


def aggregate(panel):
    return panel.T.groupby(level=0).sum().T


def prepare(source, root):
    stamps = verify_originals(source)
    registry = {}
    for site in ("Utrecht", "Boston"):
        histories = []
        for hour in (0, 2):
            native = aggregate(project(source, site, hour, None, NAMES))
            histories.append(native.add_suffix(str(hour)))
        early = pd.concat(histories, axis=1, join="inner")
        early = early[
            (early.sl0 + early.su0 >= 20) & (early.sl2 + early.su2 >= 20)
        ].sort_index()
        if early.empty:
            raise ValueError("No eligible human RNA")
        early["calibration"] = [calibration_gene(g) for g in early.index]
        chosen = set(early.index[early.calibration])
        later = aggregate(project(source, site, 4, chosen, ("sl", "su")))
        if set(later.index) - chosen:
            raise ValueError("Unauthorized four-hour target")
        early["sl4"] = later.sl.reindex(early.index)
        early["su4"] = later.su.reindex(early.index)
        if early.loc[~early.calibration, ["sl4", "su4"]].notna().any().any():
            raise ValueError("A receiving gene was opened")
        path = root / "inputs" / (site + ".csv.gz")
        early.to_csv(
            path, index_label="gene", compression={"method": "gzip", "mtime": 0}
        )
        registry[site] = {
            "eligible": len(early),
            "calibration": len(chosen),
            "held": int((~early.calibration).sum()),
            "calibration_observed": int((early.sl4 + early.su4 > 0).sum()),
            "sha256": digest(path),
        }
        print(site, registry[site], flush=True)
    immutable(
        root / "input_registry.json",
        {
            "plan": digest(root / "registered_plan.md"),
            "sources": stamps,
            "sites": registry,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    prepare(args.source, args.root)
