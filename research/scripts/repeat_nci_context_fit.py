"""Fit and select physical corrections using only an externally frozen 1,024-row supervised calibration packet."""

import io, json, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def subset_indices(ids, context):
    source = {name: i for i, name in enumerate(ids)}
    if (
        len(source) != len(ids)
        or len(set(context)) != len(context)
        or any(name not in source for name in context)
    ):
        raise ValueError("Duplicated or missing physical calibration identity")
    return np.array([source[name] for name in context])


def cutoff(dates, sites):
    unique = {s: np.unique(dates[sites == s]) for s in np.unique(sites)}
    boundaries = {s: v[(3 * len(v)) // 4] for s, v in unique.items()}
    return dates < min(boundaries.values()), np.array(
        [d >= boundaries[s] for d, s in zip(dates, sites)]
    )


def nomination(names, pred, truth, baseline, labs, cells):
    ratios = {}
    for s in np.unique(labs):
        groups = [(labs == s) & (cells == c) for c in np.unique(cells[labs == s])]
        denom = np.mean([abs(baseline[g] - truth[g]).mean() for g in groups])
        if denom <= 0:
            raise ValueError("Undefined historical ratio")
        errors = (
            np.mean(
                [abs(pred[g] - truth[g, None]).mean(axis=0) for g in groups], axis=0
            )
            / denom
        )
        ratios[str(s)] = dict(zip(names, errors.tolist()))

    def rank(k):
        a = [r[k] for r in ratios.values()]
        return max(a), sum(a) / len(a), k

    return min(names, key=rank), ratios


def make(p, fit, source, query, n):
    x = p["X"][fit]
    y = p["y"][fit]
    q = p[source + "X"][query]
    labs = p["sites"][fit]
    cells = p["cells"][fit]
    names = p["feature_names"].tolist()
    get = names.index
    if n == 83:
        anchors = ("plate_weighted_rate", "plate_weighted_median")
        physical = (
            "plate_weighted_median",
            "plate_weighted_mean",
            "plate_weighted_rate",
            "plate_half_median_rate",
        )
        models = ("ridge",)
    else:
        anchors = ("shrunk_blend", "shrunk_blend")
        physical = (
            "shrunk_growth",
            "shrunk_rate",
            "shrunk_blend",
            "monotone_shrunk_blend",
        )
        models = ("ridge", "boost")
    out = {name: q[:, get(name)] for name in physical}
    groups = np.array([a + "|" + b for a, b in zip(labs, cells)])
    _, index, nobs = np.unique(groups, return_counts=True, return_inverse=True)
    weight = 1 / nobs[index]
    for lab in np.unique(labs):
        weight[labs == lab] /= weight[labs == lab].sum()
    weight /= weight.mean()
    for model in models:
        target = y - x[:, get(anchors[0])]
        if model == "ridge":
            sc = StandardScaler().fit(x)
            est = Ridge(alpha=15.0, solver="lsqr").fit(
                sc.transform(x), target, sample_weight=weight
            )
            delta = est.predict(sc.transform(q))
        else:
            est = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=120,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                early_stopping=False,
                random_state=20261208,
            )
            est.fit(x, target, sample_weight=weight)
            delta = est.predict(q)
        out[model] = q[:, get(anchors[0])] + delta
        out[model + "_half"] = (out[model] + q[:, get(anchors[1])]) / 2
    field = sorted(out)
    return field, np.column_stack([out[key] for key in field])


def run(p, n):
    if (
        len(p["y"]) != 1024
        or len(p["ids"]) != 1024
        or not np.isfinite(p["y"]).all()
        or len(set(p["ids"])) != 1024
    ):
        raise ValueError("Unexpected supervised sample")
    if set(p) != set(
        (
            "ids",
            "y",
            "X",
            "sites",
            "cells",
            "dates",
            "query_ids",
            "query_X",
            "query_sites",
            "feature_names",
        )
    ):
        raise ValueError("Extra source fields or receiving labels in native fit")
    fit, valid = cutoff(p["dates"], p["sites"])
    names, dev = make(p, fit, "", valid, n)
    anchor = "history_median" if n == 83 else "previous_growth"
    base = p["X"][valid, p["feature_names"].tolist().index(anchor)]
    winner, ratios = nomination(
        names, dev, p["y"][valid], base, p["sites"][valid], p["cells"][valid]
    )
    field, v = make(
        p, np.ones(len(fit), bool), "query_", np.ones(len(p["query_ids"]), bool), n
    )
    if names != field or not np.isfinite(v).all() or not np.isfinite(dev).all():
        raise ValueError("Incomplete context-limited forecast")
    return dict(
        ids=p["query_ids"],
        train_ids=p["ids"],
        development_fit_ids=p["ids"][fit],
        development_validation_ids=p["ids"][valid],
        development_predictions=dev,
        development_truth=p["y"][valid],
        development_baseline=base,
        development_sites=p["sites"][valid],
        development_cells=p["cells"][valid],
        names=np.array(field),
        values=v,
        selected=winner,
        ratios=json.dumps(ratios),
        fixed="ridge_half",
    )


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
        p = dict(b)
    field = run(p, int(sys.argv[1]))
    buf = io.BytesIO()
    np.savez_compressed(buf, **field)
    sys.stdout.buffer.write(buf.getvalue())
