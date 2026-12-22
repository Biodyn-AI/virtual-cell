"""Seal independently tuned transfer controls and the published Liu baselines for a held Feng panel."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from competitive_arc_reference import SOURCE, upstream
from competitive_crispri import dump, load
from competitive_crispri_genome import target_metrics


def read_panels(scratch, registry):
    splits = registry.get("splits", registry)
    train, validation, test = (splits[k] for k in ("development", "validation", "test"))
    roster = train + validation + test
    if len(set(roster)) != len(roster):
        raise ValueError("Intervention registration contains duplicates or overlaps")
    frames, checks = {}, {}
    for name, members in (("source", roster), ("development", train), ("validation", validation)):
        path = scratch / (name + ".npz")
        with np.load(path, allow_pickle=False) as obj:
            targets, genes = obj["targets"].tolist(), obj["genes"].tolist()
            if len(set(genes)) != len(genes) or len(set(targets)) != len(targets):
                raise ValueError("Duplicate axes in " + name)
            if set(targets) - set(members) or (name == "source" and set(targets) != set(roster)):
                raise ValueError("Targets outside the registered " + name + " partition")
            if name == "source":
                axis = registry.get("genes", genes)
            if set(genes) != set(axis):
                raise ValueError("Unexpected genes in " + name)
            frames[name] = pd.DataFrame(obj["effect"], index=targets, columns=genes).loc[:, axis]
        checks[path.name] = sha256(path.read_bytes()).hexdigest()
    return frames, roster, test, checks


def validation_score(pred, truth, center, mask, minimum=100):
    values = []
    for p, y in zip(pred, truth):
        use = mask & np.isfinite(y) & np.isfinite(center)
        if use.sum() >= minimum:
            _, correlation = target_metrics(y - center, p - center, use)
            values.append(correlation)
    if not values:
        raise ValueError("No eligible validation interventions")
    return float(np.mean(values))


def similarities(donor, train, query, selected):
    # Held donor perturbations have independent KOLF outcomes. All centering uses training donors.
    matrix = donor[:, selected].astype(float)
    matrix -= np.nanmean(matrix[train], axis=0)
    matrix = np.nan_to_num(matrix)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm > 0)
    return matrix[train] @ matrix[train].T, matrix[query] @ matrix[train].T


def neighbor_weights(cross, count):
    count = min(count, cross.shape[1])
    near = np.argpartition(-cross, count - 1, axis=1)[:, :count]
    weights = np.zeros_like(cross)
    np.put_along_axis(weights, near, np.maximum(0., np.take_along_axis(cross, near, axis=1)), axis=1)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def matched_validation_mae(prediction, truth, allowed):
    differences = np.abs(prediction[:, allowed] - truth[:, allowed])
    return float(np.nanmean(differences, axis=1).mean())


def forecast(scratch, split, upstream_dir, output, receipt, mae_panel=None):
    registry = load(split)
    frames, roster, test, hashes = read_panels(scratch, registry)
    donor, training, validation = (frames[k] for k in ("source", "development", "validation"))
    genes = donor.columns.tolist()
    allowed = ~np.isin(genes, roster)
    objective = "correlation"
    if mae_panel is not None:
        with np.load(mae_panel, allow_pickle=False) as panel:
            wanted = panel["genes"].tolist()
        if len(set(wanted)) != len(wanted) or not set(wanted).issubset(set(np.asarray(genes)[allowed])):
            raise ValueError("The matched output panel must contain unique downstream genes")
        allowed = np.isin(genes, wanted)
        objective = "mae"
    valid, train = validation.index.tolist(), training.index.tolist()
    # Calculate both query groups without giving any function held receiving outcomes.
    queries = valid + test
    row_lookup = {name: i for i, name in enumerate(donor.index)}
    train_rows = np.array([row_lookup[name] for name in train])
    query_rows = np.array([row_lookup[name] for name in queries])
    truth = validation.to_numpy(dtype=float)
    y = training.to_numpy(dtype=float)
    y_mean = np.nanmean(y, axis=0)
    if not np.isfinite(y_mean).all():
        raise ValueError("Unmeasured receiving output in the registered gene axis")
    y = np.where(np.isfinite(y), y, y_mean)
    methods, best, ledger = {}, {}, {}

    def consider(method, settings, pred):
        pred = np.nan_to_num(np.asarray(pred, dtype=float))
        if pred.shape != (len(queries), len(genes)):
            raise ValueError("Unexpected prediction axes")
        if objective == "mae":
            score = matched_validation_mae(pred[:len(valid)], truth, allowed)
        else:
            score = validation_score(pred[:len(valid)], truth, y_mean, allowed)
        record = {"settings": settings, objective: score}
        ledger.setdefault(method, []).append(record)
        better = method not in best or (score < best[method][objective] if objective == "mae" else score > best[method][objective])
        if better:
            best[method] = record
            methods[method] = pred[len(valid):].astype(np.float32)

    linear, weighted = upstream(upstream_dir, "linear"), upstream(upstream_dir, "weighted")
    frames_for_liu = dict(KOLF=donor, Feng=training)
    weights = weighted.screen_weights(training, {"KOLF": donor}, ())
    weighted_pred = weighted.weighted_prediction({"KOLF": donor}, training, queries, weights)
    consider("liu_weighted", dict(weights=weights), weighted_pred.loc[queries, genes])
    pure = linear.linear_from_training(training, train, queries)
    consider("liu_training", dict(components=linear.K_PERT, alpha=linear.RIDGE_ALPHA), pure.loc[queries, genes])

    # Cache the expensive gene and perturbation PCA within each dimension. Check the
    # released defaults against its full public entry point before accepting the bank.
    all_symbols = set(genes)
    if set(roster) - all_symbols:
        raise ValueError("Released bilinear requires intervention symbols on its gene axis")
    original_y = linear._training_matrix(training, train)
    for dimension in (5, 10, 25, 50):
        embedding = linear.perturbation_embedding(frames_for_liu, "Feng", dimension)
        gene_embedding = linear.gene_embedding(original_y, genes, dimension).to_numpy(dtype=float, copy=False)
        width = gene_embedding.shape[1]
        train_embedding = embedding.loc[train].to_numpy()[:, :width].T
        query_embedding = embedding.loc[queries].to_numpy()[:, :width].T
        for alpha in (.1, 1., 10., 100.):
            transform, intercept = linear._solve_bilinear_ridge(original_y, gene_embedding, train_embedding, alpha)
            pred = (gene_embedding @ transform @ query_embedding + intercept[:, None]).T
            setting = dict(components=dimension, alpha=alpha)
            if dimension == linear.K_PERT and alpha == linear.RIDGE_ALPHA:
                reference = linear.linear_from_other_screens(frames_for_liu, "Feng", train, queries, embedding)
                exact = reference.loc[queries, genes].to_numpy()
                np.testing.assert_allclose(pred, exact, rtol=1.e-9, atol=1.e-10)
                consider("liu_bilinear", setting, exact)
            consider("tuned_bilinear", setting, pred)
    print("Registered published and tuned bilinear predictions", flush=True)

    x = donor.to_numpy(dtype=float)
    x_mean = np.nanmean(x[train_rows], axis=0)
    xc = np.nan_to_num(x - x_mean)
    yc = y - y_mean
    xp, yp = xc[train_rows][:, allowed], yc[:, allowed]
    gain = max(0., float(np.sum(xp * yp) / max(1.e-20, np.sum(xp**2))))
    direct = gain * xc
    consider("donor_scaled", dict(gain=gain), y_mean + direct[query_rows])
    gram, cross = similarities(x, train_rows, query_rows, allowed)
    eigenvalues, vectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(0., eigenvalues)
    cross_basis = cross @ vectors
    for mode in ("recipient", "donor_residual"):
        residual = yc if mode == "recipient" else yc - direct[train_rows]
        baseline = y_mean if mode == "recipient" else y_mean + direct[query_rows]
        projected = vectors.T @ residual
        for penalty in (.03, .1, .3, 1., 3., 10.):
            pred = baseline + (cross_basis / (eigenvalues + penalty)) @ projected
            consider("donor_ridge", dict(mode=mode, penalty=penalty), pred)
        for count in (1, 3, 10, 30):
            pred = baseline + neighbor_weights(cross, count) @ residual
            consider("donor_neighbors", dict(mode=mode, count=count), pred)
    chosen = (min if objective == "mae" else max)(best, key=lambda k: best[k][objective])
    methods["selected"] = methods[chosen]
    np.savez_compressed(output, targets=np.asarray(test), genes=np.asarray(genes), **methods)
    hashes[split.name] = sha256(split.read_bytes()).hexdigest()
    dump(receipt, dict(selected=chosen, best=best, validation=ledger, input_sha256=hashes,
                       source_code_sha256=SOURCE, bank_sha256=sha256(output.read_bytes()).hexdigest(),
                       held_targets=test, genes=len(genes), downstream_genes=int(allowed.sum()),
                       n_development=len(train), n_validation=len(valid), n_reserved=len(test)))
    print("Sealed", chosen, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scratch", "split", "upstream_dir", "output", "receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mae-panel", type=Path, help="Tune by validation MAE on this frozen NPZ gene axis")
    args = parser.parse_args()
    forecast(args.scratch, args.split, args.upstream_dir, args.output, args.receipt, args.mae_panel)
