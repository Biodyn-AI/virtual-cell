"""Study 757. Cross-fit the original 706 comparison on 754 serum splits."""
from itertools import combinations
import json

import numpy as np
from sklearn.linear_model import Ridge

from scripts import systems_serum_split as split
from scripts.systems_polysomes_context import scramble
from scripts.systems_polysomes_shift import shuffle
from vhcell.systems_polysomes_context import (
    MODES, calibrate, consensus, fit_experts, smooth_location, stack_matrix,
)


def predict_split(raw, groups, held, q, blocks, graph, mode):
    """Fit once, then present just one lower-state RNA pair at a time."""
    train = split.training(raw, groups, held, q)
    model = fit_experts(train["indices"], train["x"], train["labels"], blocks, graph, mode)
    test = np.flatnonzero(np.isin(groups, held))
    features, forecasts = [], []
    for k in range(raw.shape[3]):
        query = split.query(raw[:, 0, :, k], groups, held, q)
        np.testing.assert_array_equal(test, query["indices"])
        features.append(query["x"])
        forecasts.append(model(test, query["x"], k))
    values = {key:np.column_stack([pred[key] for pred in forecasts]) for key in forecasts[0]}
    return dict(indices=test, values=values, features=np.stack(features, axis=1))


def combine(raw, groups, q, outer, cache, blocks, mode):
    """Recreate 706 calibration using fold-specific features and validation scales."""
    full = cache[outer,]
    test = full["indices"]
    train = np.flatnonzero(groups != outer)
    np.testing.assert_array_equal(test, np.flatnonzero(groups == outer))
    names = [name for name in full["values"] if not name.startswith("696.")]
    y = np.full((len(train), raw.shape[3]), np.nan)
    x = np.full((*y.shape, 6), np.nan)
    oof = np.full((*y.shape, len(names)), np.nan)
    for inner in range(4):
        if inner == outer:
            continue
        validation = split.validation(raw, groups, outer, inner, q)
        pair = cache[tuple(sorted((outer, inner)))]
        # Reuse the two-group fit in both directions. Only the inner rows belong
        # to this calibration. Neither labels nor scales can use the outer rows.
        use = groups[pair["indices"]] == inner
        rows = groups[train] == inner
        np.testing.assert_array_equal(train[rows], pair["indices"][use])
        np.testing.assert_array_equal(train[rows], validation["indices"])
        y[rows] = validation["y"]
        x[rows] = pair["features"][use]
        oof[rows] = np.stack([pair["values"][k][use] for k in names], axis=2)
    if not all(np.isfinite(v).all() for v in (x, y, oof)):
        raise ValueError("Incomplete calibration")

    # The rest matches systems_polysomes_context.combine. The only query
    # covariates are the corresponding outer fit's per-rotation features.
    evidence = np.stack([full["values"][k] for k in names], axis=2)
    location = smooth_location(x)
    support = np.zeros(len(groups)) if mode == "assay_only" else blocks["source"][:, 0]
    beta = calibrate(stack_matrix(oof, x, support[train], location), y)
    query = full["features"]
    evaluation = stack_matrix(evidence, query, support[test], location)
    values = {mode:evaluation @ beta}
    info = dict(beta=beta.tolist(), location=location.tolist(), names=names)
    if mode == "integrated":
        values.update(full["values"])
        weights = consensus(oof, y)
        values["convex"] = evidence @ weights
        fit = Ridge(alpha=1.).fit(oof.reshape(-1, len(names)), y.ravel())
        values["linear_stack"] = evidence @ fit.coef_ + fit.intercept_
        keep = [i for i,k in enumerate(names) if not k.startswith("graph_")]
        ablated = calibrate(stack_matrix(oof[:,:,keep], x, support[train], location), y)
        values["no_network"] = stack_matrix(evidence[:,:,keep], query, support[test], location) @ ablated
        info.update(convex=weights.tolist(), linear=fit.coef_.tolist(),
                    intercept=float(fit.intercept_), without_graph=ablated.tolist())
    return dict(indices=test, values=values, diagnostic=info)


def run_mode(raw, groups, q, priors, mode, dest, guard):
    """Return only trained methods. The issuer prepends the 115 fixed predictions."""
    groups = np.asarray(groups)
    chromosome = priors["chromosome"]
    blocks, graph = priors["blocks"].copy(), priors["graph"]
    if (mode not in MODES or q not in (.1, 1.) or raw.ndim != 4
            or raw.shape[1:] not in ((2,2,2), (2,2,4)) or len(chromosome) != len(raw)
            or groups.dtype.kind not in "iu" or not np.array_equal(groups, split.split_axis(chromosome))
            or set(blocks) != {"source","estradiol","architecture"} or len(graph) != 3
            or any(v.shape[0] != len(raw) for v in (*blocks.values(), *graph))):
        raise ValueError("Incorrect mode, measurement shape or common technical axis")
    dest.mkdir()
    if mode == "shuffled":
        blocks, graph = scramble(blocks, graph, chromosome)
    blocks["permuted"] = shuffle(blocks["source"], chromosome)
    cache = {}
    for size in (1, 2):
        for held in combinations(range(4), size):
            guard()
            fit = predict_split(raw, groups, held, q, blocks, graph, mode)
            cache[held] = fit
            key = "".join(map(str, held))
            np.savez_compressed(dest/(key+".npz"), indices=fit["indices"], **fit["values"])
    values, diagnostics = {}, {}
    for outer in range(4):
        guard()
        fit = combine(raw, groups, q, outer, cache, blocks, mode)
        diagnostics[outer] = fit["diagnostic"]
        for key, prediction in fit["values"].items():
            if key not in values:
                values[key] = np.full((len(raw), raw.shape[3]), np.nan)
            values[key][fit["indices"]] = prediction
    if len(values) != (27 if mode == "integrated" else 1) or not all(
            np.isfinite(v).all() for v in values.values()):
        raise ValueError("Incomplete prediction field")
    (dest/"coefficients.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+"\n")
    return values
