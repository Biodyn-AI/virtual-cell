"""Adapt original H1 training ranges and Feng controls to the pinned rpinho public pipeline."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from competitive_crispri import dump, load

PANELS = ("FitnessGenes", "NonFitnessGenes")


class CachedRows:
    """Read the contiguous span once, then select rows like backed AnnData CSR indexing."""
    def __init__(self, group, columns):
        self.group = group
        self.ptr = np.asarray(group["indptr"][:], dtype=np.int64)
        self.columns = columns

    def __getitem__(self, rows):
        start, end = int(rows[0]), int(rows[-1]) + 1
        first, last = self.ptr[[start, end]]
        block = sparse.csr_matrix((self.group["data"][first:last], self.group["indices"][first:last],
                                   self.ptr[start:end + 1] - first), shape=(end - start, self.columns))
        return block[rows - start]


def log_effect(probability, control):
    return np.log1p(50000 * probability) - np.log1p(50000 * control)


def transfer_composition(control, perturbations, matched, amplitude):
    log_profile = np.log1p(50000 * control) + amplitude * log_effect(perturbations, matched)
    counts = np.expm1(np.maximum(log_profile, 0))
    return counts / counts.sum(axis=-1, keepdims=True)


def axes(work, prior, results):
    official = load(results / "competitive_crispri_pluripotent_frozen.json.gz")["feng_genome"]
    genes = (prior / PANELS[0] / "genes.txt").read_text().splitlines()
    mask = np.ones(len(genes), bool)
    for panel in PANELS:
        folder = prior / panel
        if (folder / "genes.txt").read_text().splitlines() != genes:
            raise ValueError("Different gene axes between libraries")
        mask &= np.fromfile(folder / "multiplicity.u32", "<u4") == 1
    genes = np.asarray(genes)[mask]
    pd.Series(genes).to_csv(work / "genes.csv", header=False, index=False)
    pd.Series(official["test_ids"], name="target_gene").to_csv(work / "targets.csv", index=False)
    return genes, official["test_ids"]


def prep(work, ranges, prior, results):
    import anndata as ad
    import h5py
    from competitive_arc_reference_source import CachedFile
    sys.path.insert(0, str(work / "upstream/model_v6"))
    import banks

    genes, targets = axes(work, prior, results)
    (work / "banks").mkdir(exist_ok=True)
    reference = []
    for panel in PANELS:
        folder = prior / panel
        cells = pd.read_csv(folder / "cells.tsv", sep="\t")
        original = pd.read_csv(prior / "raw" / f"GenomeWideScreen_{panel}_Cell-Metadata.tsv.gz", sep="\t",
                               usecols=["Cell_ID", "Guide_Call"])
        unassigned = original.loc[original.Guide_Call == "unassigned", "Cell_ID"].str.removeprefix("MP-")
        indices = np.flatnonzero((cells.target == "CONTROL") & cells.cell.isin(unassigned))[:1600]
        if len(indices) != 1600:
            raise ValueError("Too few verified unassigned reference cells")
        original_genes = (folder / "genes.txt").read_text().splitlines()
        counts = np.memmap(folder / "counts.u16", "<u2", "r", shape=(len(original_genes), len(cells)))
        column = pd.Index(original_genes).get_indexer(genes)
        reference.append(sparse.csr_matrix(counts[np.ix_(column, indices)].T.astype(np.int32)))
        pd.Series(cells.cell.iloc[indices]).to_csv(work / f"controls_{panel}.txt", header=False, index=False)
    matrix = sparse.vstack(reference, format="csr")
    ad.AnnData(matrix, var=pd.DataFrame(index=genes)).write_h5ad(work / "controls.h5ad", compression="gzip")
    with h5py.File(CachedFile(ranges, "train"), "r", rdcc_nbytes=4 << 20) as handle:
        obs = ad.io.read_elem(handle["obs"])
        var = ad.io.read_elem(handle["var"])
        if (pd.Index(var.index).get_indexer(genes) < 0).any():
            raise ValueError("Projected Feng readouts missing from H1")
        # The bank builder sees the original full-gene H1 matrix and its batches.
        # Only the storage adapter changes, so the source formulas run unmodified.
        backed = SimpleNamespace(obs=obs, var=var, var_names=var.index, obs_names=obs.index, n_obs=len(obs),
                                 X=CachedRows(handle["X"], len(var)), file=SimpleNamespace(close=lambda: None))
        with patch.object(banks.ad, "read_h5ad", return_value=backed):
            bank = banks.local_bank("H1", targets)
    np.savez_compressed(work / "banks/H1.npz", **bank)
    print("Reference cells, output genes, H1 training targets", matrix.shape, len(bank["targets"]), flush=True)


def freeze(work, results):
    import anndata as ad
    from hashlib import sha256

    targets = pd.read_csv(work / "targets.csv").target_gene.to_numpy(str)
    genes = pd.read_csv(work / "genes.csv", header=None)[0].to_numpy(str)
    ctrl = np.asarray(ad.read_h5ad(work / "controls.h5ad").X.sum(axis=0)).ravel().astype(float)
    ctrl /= ctrl.sum()
    path = work / "upstream/model_v6/out/feng_transfer.h5ad"
    simulated = ad.read_h5ad(path, backed="r")
    if not np.array_equal(simulated.var_names, genes):
        raise ValueError("Emitted gene axis changed")
    profiles = []
    for i, name in enumerate(targets):
        rows = slice(400 * i, 400 * (i + 1))
        if not (simulated.obs.target_gene.iloc[rows] == name).all():
            raise ValueError("Emitted intervention identities changed")
        counts = np.asarray(simulated.X[rows].sum(axis=0)).ravel().astype(float)
        profiles.append(log_effect(counts / counts.sum(), ctrl))
    simulated.file.close()
    with np.load(work / "banks/H1.npz") as bank:
        col = pd.Index(bank["genes"]).get_indexer(genes)
        rows = pd.Index(bank["targets"]).get_indexer(targets)
        available = rows >= 0
        source = bank["target_count_sums"][np.ix_(rows[available], col)].astype(float)
        matched = bank["matched_control_probability"][np.ix_(rows[available], col)].astype(float)
        source /= source.sum(1, keepdims=True)
        matched /= matched.sum(1, keepdims=True)
    controls = {}
    for amplitude, name in [(1., "h1"), (.25, "h1_quarter")]:
        prediction = np.zeros((len(targets), len(genes)))
        prediction[available] = log_effect(transfer_composition(ctrl, source, matched, amplitude), ctrl)
        controls[name] = prediction
    np.savez_compressed(work / "frozen.npz", targets=targets, genes=genes, covered=available, rpinho=profiles,
                        zero=np.zeros_like(profiles), **controls)
    inputs = {}
    for filename in ["upstream.tar.gz", "banks/H1.npz", "controls.h5ad", "genes.csv", "targets.csv",
                     "upstream/model_v6/out/feng_transfer.h5ad", "frozen.npz"]:
        h = sha256()
        with (work / filename).open("rb") as stream:
            for block in iter(lambda: stream.read(4 << 20), b""):
                h.update(block)
        inputs[filename] = h.hexdigest()
    dump(results / "competitive_open2026_frozen.json.gz", dict(targets=targets.tolist(), genes=len(genes),
         covered=targets[available].tolist(), sha256=inputs, commit="31130476e76d9f2df5d5a91b40576dbbe17e2ffd",
         arm="v5b", k=275, H1_split="train", Feng_perturbed_inputs=0))
    print("Frozen", len(targets), len(genes), int(available.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prep", "freeze"])
    parser.add_argument("work", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("ranges", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.stage == "prep":
        prep(args.work, args.ranges, args.prior, args.results)
    else:
        freeze(args.work, args.results)
