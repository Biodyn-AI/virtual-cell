"""Assess disjoint-input reproducibility for the expanded Feng iPSC benchmark."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from competitive_crispri import dump, load
from competitive_pluripotent import row_correlations


PANELS = ("FitnessGenes", "NonFitnessGenes")


def make_cells(metadata, targets, limit=24):
    assignment = metadata.Guide_Call.str.rsplit("_", n=1).str[0]
    controls = assignment.isin(["unassigned", "NonTarget"])
    cells = metadata.loc[assignment.isin(targets) | controls, ["Cell_ID", "Batch", "Cell_Line"]].copy()
    cells.columns = ["cell", "batch", "line"]
    # The published metadata prefixes each CSV header barcode with MP-.
    cells["cell"] = cells.cell.str.replace(r"^MP-", "", regex=True)
    cells["target"] = assignment.loc[cells.index].mask(controls.loc[cells.index], "CONTROL")
    keep = cells.loc[cells.target != "CONTROL", ["batch", "line"]].drop_duplicates()
    cells = cells.merge(keep, on=["batch", "line"], how="inner")
    cells["order"] = cells.cell.map(lambda s: sha256(("Feng-cell-half-v1/" + s).encode()).digest())
    cells = cells.sort_values("order")
    control = cells.target == "CONTROL"
    # Balance target-cell halves within each target. Control halves have never-shared
    # cells, chosen independently for each receiving inlet and cell line.
    counter = cells.groupby("target").cumcount()
    counter.loc[control] = cells[control].groupby(["batch", "line"]).cumcount()
    cells["half"] = counter % 2
    cells["donor"] = cells.line.str.split("_", n=1).str[0]
    cells["inlet_half"] = cells.batch.str.extract(r"Inlet(\d+)$")[0].astype(int) % 2
    return cells.loc[~control | (counter < 2 * limit)].drop(columns="order").reset_index(drop=True)


def prep(raw, scratch, results):
    registration = load(results / "competitive_expanded_split.json")
    scored = load(results / "competitive_expanded_scores.json.gz")
    target_set = set(registration["targets"])
    genes = [g for g in registration["genes"] if g not in target_set]
    for panel in PANELS:
        folder = scratch / panel
        folder.mkdir(exist_ok=True, parents=True)
        frame = pd.read_csv(raw / ("GenomeWideScreen_" + panel + "_Cell-Metadata.tsv.gz"), sep="\t")
        cells = make_cells(frame, scored["targets"])
        cells.to_csv(folder / "cells.tsv", sep="\t", index=False)
        (folder / "cells.txt").write_text("\n".join(cells.cell) + "\n")
        (folder / "genes.txt").write_text("\n".join(genes) + "\n")
        print(panel, len(cells), cells.target.nunique() - 1, flush=True)



def split_weights(cells, targets, design):
    # Each target cell contributes equally. Its comparison cells come only from the
    # same inlet and cell line. Controls used for one half never enter the other.
    half = cells.half if design == "cell_halves" else cells.inlet_half
    if design == "donor_halves":
        half = cells.donor.map(lambda d: int.from_bytes(sha256(("Feng-donor-v1/" + d).encode()).digest()[:4], "big") % 2)
    use = np.ones(len(cells), dtype=bool)
    if design.endswith("without_KOLF"):
        use &= cells.donor != "kolf"
    frame = cells.loc[use].assign(split=half[use])
    targets_map = {name: i for i, name in enumerate(targets)}
    rows, cols, weights = [], [], []
    totals = np.zeros((2, len(targets)), dtype=int)
    controls_used = [set(), set()]
    for (_, _, fold), group in frame.groupby(["batch", "line", "split"], sort=False):
        control = group[group.target == "CONTROL"].index.to_numpy()
        if len(control) < 4:
            continue
        for name, subgroup in group[group.target != "CONTROL"].groupby("target", sort=False):
            t = targets_map[name]
            row = fold * len(targets) + t
            n = len(subgroup)
            totals[fold, t] += n
            rows.extend([row] * (n + len(control)))
            cols.extend(subgroup.index)
            cols.extend(control)
            weights.extend([1.] * n + [-n / len(control)] * len(control))
            controls_used[fold].update(control)
    if controls_used[0] & controls_used[1]:
        raise ValueError("Comparison cells were shared across replicate halves")
    matrix = coo_matrix((weights, (rows, cols)), shape=(2 * len(targets), len(cells))).tocsr()
    scale = np.maximum(totals.flatten(), 1)
    matrix = matrix.multiply(1. / scale[:, None]).tocsr()
    return matrix, totals


def agreement(a, b):
    raw = row_correlations(a, b)
    ac, bc = a - a.mean(axis=0), b - b.mean(axis=0)
    centered = row_correlations(ac, bc)
    draws = np.random.default_rng(83117).integers(len(a), size=(5000, len(a)))
    shuffle = np.random.default_rng(429).permutation(len(a))
    return dict(n=len(a), genes=a.shape[1], raw=float(raw.mean()), centered=float(centered.mean()),
                median_centered=float(np.median(centered)), positive=int((centered > 0).sum()),
                centered_ci95=np.percentile(centered[draws].mean(axis=1), [2.5, 97.5]).tolist(),
                shuffled_centered=float(row_correlations(ac, bc[shuffle]).mean()))


def parallel_halves(a, b):
    # Equal-weight rows for an energy ratio. This mapping assumes independent,
    # exchangeable additive measurement errors in halves of equal size.
    ac, bc = a - a.mean(axis=0), b - b.mean(axis=0)
    ac -= ac.mean(axis=1, keepdims=True)
    bc -= bc.mean(axis=1, keepdims=True)
    power = (np.sum(ac * ac, axis=1) + np.sum(bc * bc, axis=1)) / 2.
    cross = np.sum(ac * bc, axis=1)
    pair_reliability = float(np.mean(np.divide(cross, power, out=np.zeros_like(cross), where=power > 0)))
    pooled = 2. * pair_reliability / (1. + pair_reliability)
    return dict(equal_half_energy_reliability=pair_reliability, idealized_pooled_signal_fraction=pooled,
                idealized_noise_free_to_pooled_corr=float(np.sqrt(max(0., pooled))))


def raw_agreement(scratch, results, feng_scratch):
    targets = load(results / "competitive_expanded_scores.json.gz")["targets"]
    genes = (scratch / PANELS[0] / "genes.txt").read_text().splitlines()
    mask = np.ones(len(genes), dtype=bool)
    designs = ("cell_halves", "inlet_halves", "inlet_without_KOLF", "donor_halves")
    arrays = {name: np.zeros((2, len(targets), len(genes))) for name in designs}
    n_cells = {name: np.zeros((2, len(targets)), dtype=int) for name in designs}
    inventory = {}
    for panel in PANELS:
        folder = scratch / panel
        cells = pd.read_csv(folder / "cells.tsv", sep="\t")
        counts = np.memmap(folder / "counts.u16", mode="r", dtype="<u2", shape=(len(genes), len(cells)))
        totals = np.fromfile(folder / "totals.u64", dtype="<u8")
        occurrence = np.fromfile(folder / "multiplicity.u32", dtype="<u4")
        mask &= occurrence == 1
        if (totals <= 0).any() or len(cells) != len(totals):
            raise ValueError("Invalid cell library totals")
        captured = cells[cells.target != "CONTROL"]
        inventory[panel] = dict(target_cells=len(captured), sampled_controls=len(cells) - len(captured),
                                targets=captured.target.nunique(), kolf_donor=int((captured.donor == "kolf").sum()),
                                kolf_2=int((captured.line == "kolf_2").sum()), genes_unique=int((occurrence == 1).sum()),
                                median_target_cells=float(captured.target.value_counts().median()))
        weights = {}
        for design in designs:
            weights[design], ns = split_weights(cells, targets, design)
            if np.any((n_cells[design].sum(axis=0) > 0) & (ns.sum(axis=0) > 0)):
                raise ValueError("Target assigned to multiple genome-wide libraries")
            n_cells[design] += ns
        for start in range(0, len(genes), 64):
            sl = slice(start, start + 64)
            expression = np.log1p(counts[sl].astype(float) * (10000. / totals))
            for name, weights_matrix in weights.items():
                values = weights_matrix @ expression.T
                arrays[name][:, :, sl] += values.reshape(2, len(targets), -1)
    with np.load(feng_scratch / "test.npz") as gold:
        names, outputs = gold["targets"].tolist(), gold["genes"].tolist()
        official = gold["effect"][np.ix_([names.index(t) for t in targets], [outputs.index(g) for g in genes])]
    predictors = {}
    for key, filename, method in (("project", "expanded_bank.npz", "selected"), ("liu_weighted", "liu_bank.npz", "liu_weighted")):
        with np.load(feng_scratch / filename) as forecast:
            rows, columns = forecast["targets"].tolist(), forecast["genes"].tolist()
            predictors[key] = forecast[method][np.ix_([rows.index(t) for t in targets], [columns.index(g) for g in genes])]
    output = {}
    for name, (a, b) in arrays.items():
        counts = n_cells[name]
        settings = {}
        for minimum in (2, 5, 10, 20):
            selected = (counts >= minimum).all(axis=0)
            if selected.sum() < 2:
                continue
            panel = mask & np.isfinite(official[selected]).all(axis=0)
            i = np.ix_(selected, panel)
            pair = agreement(a[i], b[i])
            pooled = (a * counts[0, :, None] + b * counts[1, :, None]) / np.maximum(1, counts.sum(axis=0))[:, None]
            pair["pooled_vs_original_overlapping_cells"] = agreement(pooled[i], official[i].astype(float))
            if name == "cell_halves":
                pair["parallel_half_assumption"] = parallel_halves(a[i], b[i])
            pair["pooled_vs_frozen"] = {label: agreement(pooled[i], mat[i].astype(float)) for label, mat in predictors.items()}
            pair["median_half_cells"] = np.median(counts[:, selected], axis=1).tolist()
            pair["targets"] = [t for t, keep in zip(targets, selected) if keep]
            settings[str(minimum)] = pair
        output[name] = settings
    return dict(inventory=inventory, splits=output)


def fixed_depth(cells, values, depths=(5, 10, 20), repeats=32):
    groups = cells.groupby(["target", "half"]).indices
    targets = sorted(t for t in set(cells.target) if all(len(groups.get((t, h), ())) >= max(depths) for h in (0, 1)))
    rng = np.random.default_rng(518753)
    scores = {d: [] for d in depths}
    for _ in range(repeats):
        # Nest the five-cell sample in the ten- and twenty-cell samples. The compared
        # targets and underlying split of control cells stay fixed at every depth.
        draws = {(t, h): rng.choice(groups[t, h], max(depths), replace=False) for t in targets for h in (0, 1)}
        for d in depths:
            a, b = (np.stack([values[draws[t, h][:d]].mean(axis=0) for t in targets]) for h in (0, 1))
            scores[d].append(row_correlations(a - a.mean(axis=0), b - b.mean(axis=0)))
    boot = rng.integers(len(targets), size=(5000, len(targets)))
    def summarize(x):
        return dict(mean=float(x.mean()), ci95=np.percentile(x[boot].mean(axis=1), [2.5, 97.5]).tolist())
    means = {d: np.mean(v, axis=0) for d, v in scores.items()}
    return dict(targets=targets, repeats=repeats, genes=values.shape[1], score={str(k):summarize(v) for k,v in means.items()},
                difference=summarize(means[max(depths)] - means[min(depths)]))


def depth_agreement(scratch):
    panels, annotations, gene_masks = [], [], []
    for panel in PANELS:
        folder = scratch / panel
        cells = pd.read_csv(folder / "cells.tsv", sep="\t")
        occurrence = np.fromfile(folder / "multiplicity.u32", dtype="<u4")
        gene_masks.append(occurrence == 1)
        totals = np.fromfile(folder / "totals.u64", dtype="<u8")
        counts = np.memmap(folder / "counts.u16", mode="r", dtype="<u2", shape=(len(occurrence), len(cells)))
        selected, rows, cols, weights = [], [], [], []
        for _, group in cells.groupby(["batch", "line", "half"]):
            control = group[group.target == "CONTROL"].index.to_numpy()
            if len(control) < 4:
                continue
            for cell in group[group.target != "CONTROL"].index:
                rows.extend([len(selected)] * (1 + len(control)))
                cols.extend([cell, *control])
                weights.extend([1.] + [-1. / len(control)] * len(control))
                selected.append(cell)
        adjust = coo_matrix((weights, (rows, cols)), shape=(len(selected), len(cells))).tocsr()
        residual = np.empty((len(selected), len(occurrence)), dtype=np.float32)
        for start in range(0, len(occurrence), 64):
            sl = slice(start, start + 64)
            expression = np.log1p(counts[sl].astype(float) * (10000. / totals))
            residual[:, sl] = adjust @ expression.T
        annotations.append(cells.loc[selected, ["target", "half"]])
        panels.append(residual)
    return fixed_depth(pd.concat(annotations, ignore_index=True), np.vstack(panels)[:, np.logical_and.reduce(gene_masks)])


def read_effects(path, genes, targets=None):
    blocks = []
    for frame in pd.read_csv(path, sep="\t", usecols=["Target", "Expressed_Gene_Symbol", "lfc"], chunksize=300000):
        use = frame.Expressed_Gene_Symbol.isin(genes)
        if targets is not None:
            use &= frame.Target.isin(targets)
        blocks.append(frame[use])
    long = pd.concat(blocks, ignore_index=True)
    long = long.drop_duplicates(["Target", "Expressed_Gene_Symbol"], keep=False)
    return long.pivot(index="Target", columns="Expressed_Gene_Symbol", values="lfc").reindex(columns=genes)


def between_screens(original, results):
    split = load(results / "competitive_expanded_split.json")
    held = load(results / "competitive_expanded_scores.json.gz")["targets"]
    genes = [g for g in split["genes"] if g not in set(split["targets"])]
    targeted = read_effects(original / "TargetedScreen_LFC_byGene.tsv.gz", genes)
    genome = read_effects(original / "GenomeWideScreen_LFC_byGene.tsv.gz", genes, targeted.index)
    common = sorted(set(genome.index).intersection(targeted.index))
    report = {}
    for name, labels in (("all_repeated", common), ("registered_repeated", sorted(set(common) & set(split["targets"]))),
                         ("held_repeated", sorted(set(common) & set(held)))):
        if len(labels) < 2:
            report[name] = dict(n=len(labels), targets=labels)
            continue
        xx, yy = genome.loc[labels].to_numpy(), targeted.loc[labels].to_numpy()
        # The pooled follow-up includes additional targeted genes outside our 1,000.
        # Exclude those genes from both response axes so identification stays downstream.
        panel = np.isfinite(xx).all(axis=0) & np.isfinite(yy).all(axis=0) & ~np.isin(genes, common)
        report[name] = dict(**agreement(xx[:, panel], yy[:, panel]), targets=labels)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "raw", "followup", "depth"])
    for key in ("raw", "scratch", "results"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        prep(args.raw, args.scratch, args.results)
    elif args.stage == "raw":
        report = raw_agreement(args.scratch, args.results, args.raw)
        dump(args.results / "competitive_expanded_reliability_raw.json.gz", report)
    elif args.stage == "depth":
        dump(args.results / "competitive_expanded_reliability_depth.json.gz", depth_agreement(args.scratch))
    else:
        report = between_screens(args.raw, args.results)
        dump(args.results / "competitive_expanded_reliability_followup.json.gz", report)
