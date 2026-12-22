"""Evaluate frozen 2026 H1-only forecasts on independent Feng raw and adjusted effects."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from competitive_crispri import dump, load
from competitive_open2026_transfer import PANELS, log_effect


def prepare_scoring(work, raw):
    targets = pd.read_csv(work / "targets.csv").target_gene.tolist()
    genes = pd.read_csv(work / "genes.csv", header=None)[0].tolist()
    for panel in PANELS:
        folder = work / panel
        folder.mkdir(exist_ok=True)
        original = pd.read_csv(raw / f"GenomeWideScreen_{panel}_Cell-Metadata.tsv.gz", sep="\t",
                               usecols=["Cell_ID", "Batch", "Cell_Line", "Guide_Call"])
        target = original.Guide_Call.str.rsplit("_", n=1).str[0]
        cells = original.loc[target.isin(targets) | (original.Guide_Call == "unassigned")].copy()
        cells.columns = [dict(Cell_ID="cell", Batch="batch", Cell_Line="line", Guide_Call="guide")[c]
                         for c in cells.columns]
        cells["target"] = target.loc[cells.index].mask(cells.guide == "unassigned", "CONTROL")
        cells["cell"] = cells.cell.str.removeprefix("MP-")
        excluded = set((work / f"controls_{panel}.txt").read_text().splitlines())
        cells = cells[~cells.cell.isin(excluded)].copy()
        pairs = cells.loc[cells.target != "CONTROL", ["batch", "line"]].drop_duplicates()
        cells = cells.merge(pairs, on=["batch", "line"])
        cells["order"] = cells.cell.map(lambda cell: sha256(("open2026-score/" + cell).encode()).digest())
        cells = cells.sort_values("order")
        treatments = cells[cells.target != "CONTROL"]
        controls = cells[cells.target == "CONTROL"].groupby(["batch", "line"]).head(48)
        cells = pd.concat([treatments, controls], ignore_index=True)
        cells[["cell", "batch", "line", "target"]].to_csv(folder / "cells.tsv", sep="\t", index=False)
        (folder / "cells.txt").write_text("\n".join(cells.cell) + "\n")
        (folder / "genes.txt").write_text("\n".join(genes) + "\n")
        print(panel, len(cells), len(treatments), len(controls), flush=True)


def matched_bulk(cells, counts, targets):
    nt, ng = len(targets), counts.shape[1]
    totals = np.zeros((nt, ng))
    reference = np.zeros_like(totals)
    sample_sizes = np.zeros(nt, int)
    ix = {t: i for i, t in enumerate(targets)}
    for _, sub in cells.groupby(["batch", "line"], sort=False):
        baseline = sub.index[sub.target == "CONTROL"]
        if not len(baseline):
            continue
        c = counts[baseline].sum(0, dtype=float)
        if not c.sum():
            continue
        c /= c.sum()
        for target, pert in sub[sub.target != "CONTROL"].groupby("target", sort=False):
            t = ix[target]
            x = counts[pert.index].sum(0, dtype=float)
            reference[t] += c * x.sum()
            totals[t] += x
            sample_sizes[t] += len(pert)
    depth = np.maximum(1., totals.sum(1, keepdims=True))
    return totals / depth, reference / depth, sample_sizes


def row_metrics(measured, predicted):
    a = measured - measured.mean(axis=1, keepdims=True)
    b = predicted - predicted.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    r = np.divide((a * b).sum(1), scale, out=np.zeros(len(scale)), where=scale > 1e-15)
    return r, np.abs(measured - predicted).mean(1)


def summarize(truth, predictions, names, mask, quantitative):
    truth = truth[mask]
    rng = np.random.default_rng(20261128)
    draws = rng.integers(len(truth), size=(10000, len(truth)))
    output, correlations, errors = {}, {}, {}
    for name, entire in predictions.items():
        pred = entire[mask]
        corr, error = row_metrics(truth, pred)
        specific, _ = row_metrics(truth - truth.mean(0), pred - pred.mean(0))
        output[name] = dict(correlation=float(corr.mean()), specificity=float(specific.mean()))
        if quantitative:
            output[name]["mae"] = float(error.mean())
        correlations[name], errors[name] = corr, error
    for name, vals in output.items():
        for metric, measure in [("correlation", correlations), ("mae", errors)]:
            if metric == "mae" and not quantitative:
                continue
            delta = measure["rpinho"] - measure[name]
            vals["rpinho_minus_" + metric] = [float(delta.mean()), *np.quantile(delta[draws].mean(1), [.025, .975]).tolist()]
    return dict(targets=names[mask].tolist(), n=int(mask.sum()), genes=truth.shape[1], methods=output)


def score(work, results, adjusted, old_kernel, liu):
    seal = load(results / "competitive_open2026_frozen.json.gz")
    if sha256((work / "frozen.npz").read_bytes()).hexdigest() != seal["sha256"]["frozen.npz"]:
        raise ValueError("Prediction bank changed since freeze")
    bank = np.load(work / "frozen.npz")
    targets, genes = bank["targets"], bank["genes"]
    strict = np.ones(len(genes), bool)
    for values in load(results / "competitive_pluripotent_split.json")["splits"].values():
        strict &= ~np.isin(genes, values)
    cells, matrices = [], []
    for panel in PANELS:
        folder = work / panel
        if not (np.fromfile(folder / "multiplicity.u32", "<u4") == 1).all():
            raise ValueError("Feng gene ambiguity")
        frame = pd.read_csv(folder / "cells.tsv", sep="\t")
        cells.append(frame)
        matrices.append(np.memmap(folder / "counts.u16", "<u2", "r", shape=(len(genes), len(frame))).T)
    sample = pd.concat(cells, ignore_index=True)
    if sample.cell.duplicated().any():
        raise ValueError("Cell barcodes repeat across libraries")
    pert, ctrl, n = matched_bulk(sample, np.vstack(matrices), targets)
    raw = log_effect(pert, ctrl)[:, strict]
    predictions = {m: bank[m][:, strict] for m in ["rpinho", "h1", "h1_quarter", "zero"]}
    out = dict(strict_downstream_genes=int(strict.sum()), available_counts=dict(zip(targets.tolist(), n.tolist())))
    for label, eligible in [("raw_all", n >= 10), ("raw_H1_supported", (n >= 10) & bank["covered"])]:
        out[label] = summarize(raw, predictions, targets, eligible, True)
    with np.load(adjusted) as study:
        row = pd.Index(study["targets"]).get_indexer(targets)
        col = pd.Index(study["genes"]).get_indexer(genes[strict])
        if min(row.min(), col.min()) < 0:
            raise ValueError("Feng aligned effect axes changed")
        ref = study["effect"][np.ix_(row, col)]
        eligible = np.isfinite(ref).sum(1) >= 100
        common = np.isfinite(ref[eligible]).all(0)
    gene_names = genes[strict][common]
    info = load(results / "competitive_crispri_pluripotent_frozen.json.gz")["feng_genome"]
    if sha256(old_kernel.read_bytes()).hexdigest() != info["bank_sha256"]:
        raise ValueError("Project kernel differs from its locked state")
    external = {m: p[:, common] for m, p in predictions.items()}
    with np.load(liu) as published, np.load(old_kernel) as kernel:
        rows = pd.Index(published["targets"]).get_indexer(targets)
        cols = pd.Index(published["genes"]).get_indexer(gene_names)
        if min(rows.min(), cols.min()) < 0:
            raise ValueError("Published output axes changed")
        external.update(liu_weighted=published["feng_genome_weighted_five"][np.ix_(rows, cols)],
                        project_kernel=kernel[info["chosen"]][:, cols], calibrated_h1=kernel["direct_H1"][:, cols])
    for label, chosen in [("adjusted_all", eligible), ("adjusted_H1_supported", eligible & bank["covered"])]:
        out[label] = summarize(ref[:, common], external, targets, chosen, False)
    np.savez_compressed(work / "measured.npz", targets=targets, genes=genes[strict], raw=raw, n=n,
                        adjusted=ref, adjusted_common=common)
    dump(results / "competitive_open2026_scores.json.gz", out)
    for label, section in out.items():
        if isinstance(section, dict) and "methods" in section:
            print(label, section["n"], section["genes"],
                  {m: round(s["correlation"], 5) for m, s in section["methods"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "score"])
    p.add_argument("work", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--adjusted", type=Path)
    p.add_argument("--old-kernel", type=Path)
    p.add_argument("--liu", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare_scoring(a.work, a.raw)
    else:
        score(a.work, a.results, a.adjusted, a.old_kernel, a.liu)
