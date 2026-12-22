"""Reconstruct four-hour bulk fractions from deposited converted and total read counts."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_bulk_rna_release import NOMINEE, REGISTRATION
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest


def fractions(counts):
    counts = np.asarray(counts)
    if (counts.ndim != 3 or counts.shape[2] != 2 or not np.issubdtype(counts.dtype, np.integer)
            or (counts < 0).any() or (counts[..., 0] > counts[..., 1]).any()):
        raise ValueError("Invalid physical read counts")
    converted, total = counts.sum(axis=1).T
    return np.divide(converted, total, out=np.full(len(total), np.nan), where=total > 0)


def leave_one_replicate_out(counts, j):
    return fractions(counts[:, j:j+1]), fractions(np.delete(counts, j, axis=1))


def san_diego(source, genes, hour=4):
    releases = json.loads((source / "ucsd_control/acquisition.json").read_text())
    records = sorted((r for r in releases if r["hours"] == hour), key=lambda r: r["replicate"])
    if [r["replicate"] for r in records] != [1, 2, 3]:
        raise ValueError("Missing or repeated San Diego physical library")
    matrices, evidence = [], {}
    for record in records:
        path = source / "ucsd_control" / record["url"].split("/")[-1]
        evidence[path.name] = digest(path)
        if evidence[path.name] != record["sha256"]:
            raise ValueError("San Diego checksum mismatch")
        with gzip.open(path, "rt") as stream:
            version, annotation = stream.readline(), stream.readline()
            if "v0.4.3" not in version or not annotation.strip().endswith("36b0cd069f10adee97ce2352b238d75f"):
                raise ValueError("Conversion caller or annotation changed")
            table = pd.read_csv(stream, sep="\t", usecols=["Name", "ReadCount", "TcReadCount"])
        keys = table["Name"].str.replace(r"\.\d+$", "", regex=True)
        single = ~keys.duplicated(keep=False)
        aligned = table.loc[single, ["TcReadCount", "ReadCount"]].set_axis(keys[single])
        # An absent annotation differs from a measured row with zero reads.
        matrices.append(aligned.loc[genes].to_numpy())
    return np.stack(matrices, axis=1), evidence


def melbourne(source, genes, hour=4):
    columns = [f"SLAM-K562-S2-T-{hour}-{replicate}" for replicate in (1, 2)]
    matrices, evidence = [], {}
    for kind in ("Nascent", "Total"):
        (path,) = source.glob("GSE229304*ReadCounts_" + kind + ".tsv.gz")
        registered = json.loads(path.with_suffix(path.suffix + ".header.json").read_text())
        evidence[path.name] = digest(path)
        if evidence[path.name] != registered["sha256"]:
            raise ValueError("Melbourne checksum mismatch")
        table = pd.read_csv(path, sep="\t", usecols=["gene_id", *columns]).set_index("gene_id")
        if not table.index.is_unique:
            raise ValueError("Ambiguous Melbourne gene")
        matrices.append(table.loc[genes, columns].to_numpy())
    return np.stack(matrices, axis=-1), evidence


def open_measurements(root, source, copy_root):
    # Both original forecasts and their independent archival copy must predate decoding.
    seal_file = root / "forecast_seal.json"
    seal = json.loads(seal_file.read_text())
    if (seal["registration"] != REGISTRATION or digest(root / "registration.json") != REGISTRATION
            or seal["methods"] != 1206 or seal["nominee"] != NOMINEE
            or digest(root / "all_forecasts.npz") != seal["forecasts"]
            or digest(copy_root / "forecast_seal.json") != digest(seal_file)
            or digest(copy_root / "all_forecasts.npz") != seal["forecasts"]):
        raise ValueError("Complete original and archived numerical forecasts are required")
    genes = (root / "inputs/common_genes.txt").read_text().splitlines()
    with np.load(root / "all_forecasts.npz") as bank:
        expected = [s + "/" + g for s in ("Melbourne", "SanDiego") for g in genes]
        if bank["ids"].tolist() != expected or len(genes) != 3557:
            raise ValueError("Gene enrollment differs from forecast")
    held = root / "held"
    held.mkdir(exist_ok=True)
    for site, reader in (("Melbourne", melbourne), ("SanDiego", san_diego)):
        counts, raw = reader(source, genes)
        observations = fractions(counts)
        path = held / (site + ".npz")
        if path.exists():
            with np.load(path) as old:
                if (old["genes"].tolist() != genes or str(old["seal"]) != digest(seal_file)
                        or not np.array_equal(old["counts"], counts)):
                    raise ValueError("Existing held measurement differs")
        else:
            tmp = path.with_suffix(".pending.npz")
            np.savez_compressed(tmp, genes=np.asarray(genes), counts=counts, seal=digest(seal_file))
            tmp.replace(path)
        immutable(held / (site + ".json"), {"raw": raw, "held": digest(path), "seal": digest(seal_file),
                  "observed": int(np.isfinite(observations).sum()), "physical_replicates": counts.shape[1]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "archived_forecasts"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    open_measurements(args.root, args.source, args.archived_forecasts)
