"""Diagnose whether combining physical and empirical count rules transfers between earlier institutions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json
from scipy import sparse
from scipy.optimize import linprog

DIRECT = [
    "previous/native/ridge/1",
    "previous/native/ridge/100",
    "previous/native/extra_trees/3",
    "previous/native/forest/3",
    "previous/native/svr/0.3",
    "previous/transfer/generic/local_ridge",
]
BIOLOGICAL = [
    "previous/native/coupled/overlap_residual_ensemble",
    "previous/native/coupled/instance_mass_and_image",
    "previous/native/coupled/partial_physics_50",
    "previous/transfer/coupled/optical_local_blend",
]
ABLATIONS = [
    "previous/native/ablation/no_object_residual_ensemble",
    "previous/native/ablation/no_area_residual_ensemble",
    "previous/native/native_mass/no_occupancy",
    "previous/native/native_mass/no_count",
]


def unit_weights(groups):
    unique, ids, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1 / (len(unique) * n[ids])


def fit_weights(x, y, observed_weights, penalty):
    n, m = x.shape
    # Fit a simplex mixture under absolute log-count loss and shrink toward the uniform mixture.
    loss = sparse.bmat(
        [[x, -sparse.eye(n), None], [-x, -sparse.eye(n), None]], format="csr"
    )
    loss = sparse.hstack([loss, sparse.csr_matrix((2 * n, m))], format="csr")
    identity = sparse.eye(m)
    regularizer = sparse.bmat(
        [
            [identity, sparse.csr_matrix((m, n)), -identity],
            [-identity, sparse.csr_matrix((m, n)), -identity],
        ],
        format="csr",
    )
    rhs = np.r_[y, -y, np.full(m, 1 / m), np.full(m, -1 / m)]
    eq = np.zeros((1, m + n + m))
    eq[0, :m] = 1
    sol = linprog(
        np.r_[np.zeros(m), observed_weights, np.full(m, penalty)],
        A_ub=sparse.vstack([loss, regularizer], format="csr"),
        b_ub=rhs,
        A_eq=eq,
        b_eq=[1],
        bounds=(0, None),
        method="highs",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x[:m]


def analyse(root):
    folds = [
        json.loads(gzip.decompress(p.read_bytes()))["fold"]
        for p in sorted(root.glob("fold_*.json.gz"))
    ]
    sites = sorted({f["site"] for f in folds})
    if len(sites) < 2:
        raise ValueError("Need distinct original historical studies")
    methods = sorted(folds[0]["forecasts"])
    arrays = {}
    for site in sites:
        local = [f for f in folds if f["site"] == site]
        groups = np.concatenate([f["groups"] for f in local])
        y = np.log2(1 + np.concatenate([f["actual"] for f in local]))
        preds = np.log2(
            1
            + np.vstack(
                [np.column_stack([f["forecasts"][k] for k in methods]) for f in local]
            )
        )
        arrays[site] = (preds, y, unit_weights(groups), groups)
    reports = {}
    for target in sites:
        tx, ty, tw, groups = arrays[target]
        rest = [arrays[s] for s in sites if s != target]
        hx = np.vstack([v[0] for v in rest])
        hy = np.concatenate([v[1] for v in rest])
        hw = np.concatenate([v[2] / len(rest) for v in rest])
        estimates = {}
        learned = {}
        pools = {
            "direct": DIRECT,
            "physical": BIOLOGICAL,
            "direct_plus_physical": DIRECT + BIOLOGICAL,
            "direct_plus_ablation": DIRECT + ABLATIONS,
            "direct_physical_ablation": DIRECT + BIOLOGICAL + ABLATIONS,
        }
        for name, components in pools.items():
            idx = [methods.index(k) for k in components]
            source = hx[:, idx]
            query = tx[:, idx]
            risk = hw @ np.abs(source - hy[:, None])
            min_index = int(np.argmin(risk))
            estimates[name + "/best_historical"] = query[:, min_index]
            estimates[name + "/mean"] = query.mean(axis=1)
            estimates[name + "/median"] = np.median(query, axis=1)
            w = np.maximum(risk, 1e-8) ** -2
            w /= w.sum()
            estimates[name + "/inverse_error"] = query @ w
            for penalty in (0, 0.01, 0.05):
                w = fit_weights(source, hy, hw, penalty)
                key = f"{name}/simplex_{penalty}"
                estimates[key] = query @ w
                learned[key] = dict(zip(components, w.tolist(), strict=True))
        err0 = tw @ np.abs(tx - ty[:, None])
        scores = {k: float(tw @ np.abs(v - ty)) for k, v in estimates.items()}
        joint = dict(zip(methods, err0.tolist(), strict=True))
        joint.update(scores)
        best = min(joint, key=joint.get)
        reports[target] = {
            "training_sites": [s for s in sites if s != target],
            "test_groups": len(np.unique(groups)),
            "original_methods": len(methods),
            "strongest_original": {
                "name": methods[int(np.argmin(err0))],
                "error": float(err0.min()),
            },
            "best_overall": {"name": best, "error": joint[best]},
            "new_scores": scores,
            "weights_fit_outside_site": learned,
            "representative_group_errors": {
                k: {
                    str(g): float(np.mean(np.abs(v[groups == g] - ty[groups == g])))
                    for g in np.unique(groups)
                }
                for k, v in estimates.items()
            },
        }
    return {
        "scope": "retrospective cross-institution development; numerical weights fit entirely outside each assessed study; model classes motivated by prior development",
        "prior_summary_sha256": digest(root / "numerical_summary.json"),
        "sites": reports,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folds", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    protected_json(a.out, analyse(a.folds))
