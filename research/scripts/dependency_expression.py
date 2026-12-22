"""Predict response to a compound using its target's measured RNA and inferred fitness."""

import argparse
import hashlib
import io
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from superiority_dependency_bridge import (
    candidates,
    features,
    inferred_targets,
    ridge,
    select_blend,
)


def fixed_derangement(mapping, count):
    if count < 2:
        raise ValueError("At least two targets are needed for a sham pairing.")
    return (mapping + 1) % count


def target_head(
    expression, dependency, y, training, receiving, mapping, signed, mode="both"
):
    e, eq = features(expression[training], expression[receiving])
    g, gq = features(dependency[training], dependency[receiving])
    pred = np.empty((len(receiving), len(mapping)))
    for j, k in enumerate(mapping):
        mask = np.isfinite(y[:, j])

        def design(rna, fitness):
            if mode == "rna":
                return rna[:, [k]]
            if mode == "fitness":
                return fitness[:, [k]]
            return np.column_stack(
                (rna[:, k], fitness[:, k], rna[:, k] * fitness[:, k])
            )

        x = design(e, g)[mask]
        q = design(eq, gq)
        center = x.mean(0)
        x = x - center
        q = q - center
        yj = y[mask, j]
        mean = yj.mean()
        centered = yj - mean
        penalty = 5.0
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * penalty, x.T @ centered)
        idx = 1 if mode == "both" else 0
        if signed and mode != "rna" and coef[idx] < 0:
            # One bound-constrained coefficient. Refit the remaining free coordinates.
            free = np.arange(len(coef)) != idx
            coef[idx] = 0.0
            if free.any():
                xf = x[:, free]
                coef[free] = np.linalg.solve(
                    xf.T @ xf + penalty * np.eye(sum(free)), xf.T @ centered
                )
        pred[:, j] = mean + q @ coef
    return pred


def global_expression(x, expression, tissue, y, t, q):
    e, f = features(expression[t], expression[q])
    g, h = features(x[t], x[q])
    old = tissue[t]
    future = tissue[q]
    labels = np.unique(old)
    a = np.equal.outer(old, labels).astype(float)
    b = np.equal.outer(future, labels).astype(float)
    ek, ec = e @ e.T / e.shape[1], f @ e.T / e.shape[1]
    fk, fc = g @ g.T / g.shape[1], h @ g.T / g.shape[1]
    tk, tc = a @ a.T, b @ a.T
    result = {}
    for name, k, c in [
        ("all_rna", ek, ec),
        ("all_rna_tissue", ek + 0.5 * tk, ec + 0.5 * tc),
        (
            "all_rna_fitness_tissue",
            0.5 * (ek + fk) + 0.5 * tk,
            0.5 * (ec + fc) + 0.5 * tc,
        ),
    ]:
        for alpha in (0.1, 0.5, 2.0):
            result[name + "_" + str(alpha)] = ridge(k, c, y, alpha)
    m = np.c_[e, g] / np.sqrt(2)
    n = np.c_[f, h] / np.sqrt(2)
    d = (
        np.maximum(0, (m * m).sum(1)[:, None] + (m * m).sum(1)[None, :] - 2 * m @ m.T)
        / m.shape[1]
    )
    dq = (
        np.maximum(0, (n * n).sum(1)[:, None] + (m * m).sum(1)[None, :] - 2 * n @ m.T)
        / m.shape[1]
    )
    result["all_rna_fitness_rbf"] = ridge(
        np.exp(-d / 2) + 0.5 * tk, np.exp(-dq / 2) + 0.5 * tc, y, 0.5
    )
    for name, xx, qq in [("rna", e, f), ("rna_fitness", np.c_[e, g], np.c_[f, h])]:
        tree = ExtraTreesRegressor(
            n_estimators=100,
            min_samples_leaf=4,
            max_features=0.6,
            random_state=837,
            n_jobs=1,
        )
        tree.fit(np.c_[xx, a], np.where(np.isfinite(y), y, np.nanmedian(y, 0)))
        result[name + "_tissue_trees"] = tree.predict(np.c_[qq, b])
    return result


def produce(d):
    x, e, lab, y, training = (
        d[k] for k in ["x", "expression", "tissue", "y", "training"]
    )
    g = inferred_targets(d["aux_x"], d["aux_measured"], x, d["direct"])
    ti = d["target_index"]
    sh = fixed_derangement(ti, g.shape[1])
    hist = np.flatnonzero(training)
    fut = np.flatnonzero(~training)
    folds = np.array(
        [
            int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4
            for i in d["patients"][hist]
        ]
    )

    def models(t, q, obs):
        old = candidates(x, lab, g, obs, t, q, ti, sh)
        glob = global_expression(x, e, lab, obs, t, q)
        heads = {
            k: target_head(e, g, obs, t, q, m, signed, mode)
            for k, m, signed, mode in [
                ("named", ti, True, "both"),
                ("swapped", sh, True, "both"),
                ("unconstrained", ti, False, "both"),
                ("rna_target", ti, False, "rna"),
                ("fitness_target", ti, True, "fitness"),
            ]
        }
        return old | glob | heads

    oof = {}
    for fold in range(4):
        h = folds != fold
        for k, v in models(hist[h], hist[~h], y[h]).items():
            oof.setdefault(k, np.full_like(y, np.nan))[~h] = v
    pred = models(hist, fut, y)

    def cvpick(keys):
        err = np.array([np.nanmean(abs(oof[k] - y), 0) for k in keys])
        ix = np.argmin(err, 0)
        col = np.arange(y.shape[1])
        return (np.stack([v[k] for k in keys])[ix, :, col].T for v in (oof, pred))

    def add(k, pair):
        oof[k], pred[k] = pair

    oldkeys = [
        "median",
        "tissue",
        "linear_0.05",
        "linear_0.5",
        "linear_2.0",
        "rbf",
        "all_inferred",
        "trees",
    ]
    add("prior_generic", cvpick(oldkeys))
    w = select_blend(y, oof["prior_generic"], oof["target"])
    pred["prior_coupled"] = pred["prior_generic"] + w * (
        pred["target"] - pred["prior_generic"]
    )
    exprkeys = [
        k for k in pred if k.startswith("all_rna") or k.endswith("_tissue_trees")
    ]
    add("global_cv", cvpick(oldkeys + exprkeys))
    fixed = [
        "linear_0.5",
        "all_rna_tissue_0.5",
        "all_rna_fitness_tissue_0.5",
        "all_rna_fitness_rbf",
        "rna_fitness_tissue_trees",
    ]
    add("global_equal", (np.mean([v[k] for k in fixed], axis=0) for v in (oof, pred)))
    add("global", (0.5 * (v["global_cv"] + v["global_equal"]) for v in (oof, pred)))
    for name, head in [
        ("coupled_expression", "named"),
        ("sham_coupled", "swapped"),
        ("unsigned_coupled", "unconstrained"),
        ("target_rna_only_coupled", "rna_target"),
        ("no_target_rna_coupled", "fitness_target"),
    ]:
        w = select_blend(y, oof["global"], oof[head])
        pred[name] = pred["global"] + w * (pred[head] - pred["global"])
    pred["fixed_equal_named"] = (pred["global"] + pred["named"]) / 2
    pred["fixed_equal_sham"] = (pred["global"] + pred["swapped"]) / 2
    pred["prior_equal"] = (pred["prior_generic"] + pred["target"]) / 2
    return dict(
        patients=d["patients"][fut],
        ids=d["ids"][fut],
        targets=ti,
        drugs=d["drugs"],
        bucket=d["bucket"][fut],
        tissue=lab[fut],
        names=np.array(list(pred)),
        forecasts=np.stack(list(pred.values())).astype("f4"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs")
    p.add_argument("forecasts")
    a = p.parse_args()
    with np.load(
        io.BytesIO(sys.stdin.buffer.read()) if a.inputs == "-" else a.inputs
    ) as f:
        vals = produce(dict(f))
    if a.forecasts == "-":
        stream = io.BytesIO()
        np.savez_compressed(stream, **vals)
        sys.stdout.buffer.write(stream.getvalue())
    else:
        np.savez_compressed(a.forecasts, **vals)
