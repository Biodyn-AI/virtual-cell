"""Estimate a HeLa cell's next displacement from positions at preceding twenty-minute intervals."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import nnls

TASKS = ("numeric", "boosted", "tabicl", "tabdpt", "kumo_small", "kumo_large")
NOMINEE = "coupled/robust_motion_and_tabicl"


def reference_families(families):
    return np.array(
        [
            hashlib.sha256(("motion-reference-family/" + str(f)).encode()).digest()[0]
            < 128
            for f in families
        ]
    )


def examples(z, issue, disjoint=False):
    delta = np.diff(z["pos"], axis=1)
    ref = reference_families(z["family"]) if disjoint else np.ones(len(delta), bool)
    available = delta[(z["issue"] <= issue) & ref]
    histories = []
    targets = []
    # No seventh (future) displacement enters the bank, even for an earlier calendar block.
    for j in (3, 4, 5):
        h = np.full((len(available), 6, 2), np.nan)
        h[:, -j:] = available[:, :j]
        histories.append(h)
        targets.append(available[:, j])
    return (
        np.concatenate(histories),
        np.concatenate(targets),
        delta[(z["issue"] == issue) & (~ref if disjoint else True)],
    )


def aligned(h):
    axis = h[:, -1] + 0.5 * h[:, -2] + 0.25 * h[:, -3]
    for j in (1, 2, 3):
        absent = np.linalg.norm(axis, axis=1) < 1e-10
        axis[absent] = h[absent, -j]
    norm = np.linalg.norm(axis, axis=1)
    axis = axis / np.maximum(norm[:, None], 1e-12)
    perp = np.c_[-axis[:, 1], axis[:, 0]]
    # Select a handedness from the observed path; reflection of the image preserves these coordinates.
    cross = np.einsum("nkd,nd->nk", np.nan_to_num(h), perp)
    order = np.argmax(abs(cross), axis=1)
    sign = np.sign(cross[np.arange(len(h)), order])
    sign[abs(cross).max(1) < 1e-10] = 0
    axes = np.stack([axis, perp * sign[:, None]], axis=1)
    return np.einsum("nkd,njd->nkj", h, axes), axes


def restore(v, axes):
    return np.einsum("nj,njd->nd", v, axes)


def design(h):
    recent = h[:, -3:]
    speed = np.linalg.norm(recent, axis=2)
    summary = np.nanmean(h, axis=1)
    return np.c_[
        recent.reshape(len(h), 6),
        summary,
        speed,
        np.nanmean(np.linalg.norm(h, axis=2), 1),
        np.linalg.norm(np.sum(recent, axis=1), axis=1),
        np.sum(recent[:, 0] * recent[:, 1], 1),
        np.sum(recent[:, 1] * recent[:, 2], 1),
    ]


def ou(h, y, q, noise):
    # Integrated stationary OU velocity over a unit observation interval, plus i.i.d. position noise.
    p = np.concatenate([h[:, -3:], y[:, None]], 1)
    drift = p.mean(axis=(0, 1))
    u = p - drift
    ac = np.array(
        [np.sum(u[:, : 4 - i] * u[:, i:], axis=2).mean() / 2 for i in range(4)]
    )
    best = np.inf
    best_cov = None
    for rate in np.geomspace(0.04, 8, 64):
        rho = np.exp(-rate)
        cov = (
            np.r_[2 * (rate - 1 + rho), (1 - rho) ** 2 * rho ** np.arange(3)] / rate**2
        )
        cols = np.c_[cov, np.array([2.0, -1.0, 0.0, 0.0])] if noise else cov[:, None]
        coef, _ = nnls(cols, ac)
        fitted = cols @ coef
        err = np.square(ac - fitted).sum()
        if err < best:
            best = err
            best_cov = fitted
    weights = np.linalg.solve(
        toeplitz(best_cov[:3]) + np.eye(3) * (best_cov[0] * 1e-5 + 1e-9),
        best_cov[1:4][::-1],
    )
    return drift + np.einsum("k,nkd->nd", weights, q[:, -3:] - drift)


def robust_ar(h, y, q):
    # Use one coefficient for x and y. Pool the directional information of both image axes.
    scale = max(np.median(np.linalg.norm(h[:, -3:], axis=2)), 1e-6)

    def terms(v):
        last = v[:, -3:] / scale
        lens = np.linalg.norm(last, axis=2).sum(1)
        straight = np.linalg.norm(last.sum(1), axis=1) / np.maximum(lens, 1e-8)
        speed = lens / (3 + lens)
        return np.concatenate(
            [
                last,
                last * (straight[:, None, None] - 0.5),
                last * (speed[:, None, None] - 0.5),
            ],
            1,
        )

    X = terms(h)
    response = y / scale
    w = np.ones(len(X))
    beta = np.zeros(X.shape[1])
    for _ in range(8):
        gram = np.einsum("nki,nli,n->kl", X, X, w)
        rhs = np.einsum("nki,ni,n->k", X, response, w)
        beta = np.linalg.solve(gram + np.diag([4.0] * 3 + [18.0] * 6), rhs)
        error = np.linalg.norm(np.einsum("nki,k->ni", X, beta) - response, axis=1)
        # Smoothed geometric absolute error prevents one perfectly repeated coordinate dominating.
        w = 1 / np.maximum(error, 0.15)
        w /= w.mean()
    return scale * np.einsum("nki,k->ni", terms(q), beta)


def numeric(h, y, q):
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = {
        "stationary": np.zeros((len(q), 2)),
        "last": q[:, -1],
        "half_last": q[:, -1] / 2,
        "mean_velocity": q.mean(1),
        "median_velocity": np.median(q, 1),
        "drift": np.broadcast_to(y.mean(0), (len(q), 2)),
        "ou/latent": ou(h, y, q, False),
        "ou/observation_noise": ou(h, y, q, True),
        "robust_ar": robust_ar(h, y, q),
    }
    for orientation in ("raw", "aligned"):
        if orientation == "aligned":
            th, ta = aligned(h)
            qh, qa = aligned(q)
            target = np.einsum("ni,nji->nj", y, ta)
        else:
            th, qh, target = h, q, y
        X, Q = design(th), design(qh)
        estimators = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=15.0)),
            "neighbors": make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(n_neighbors=min(25, len(y)), weights="distance"),
            ),
            "extra": ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=6, random_state=42, n_jobs=2
            ),
            "boost": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=150,
                min_samples_leaf=10,
                random_state=42,
            ),
        }
        for name, m in estimators.items():
            val = np.column_stack([m.fit(X, target[:, j]).predict(Q) for j in (0, 1)])
            out[orientation + "/" + name] = (
                restore(val, qa) if orientation == "aligned" else val
            )
    return out


def learned(h, y, q, task, weights):
    out = {}
    for orientation in ("aligned", "raw") if task == "tabicl" else ("aligned",):
        if orientation == "aligned":
            th, ta = aligned(h)
            qh, qa = aligned(q)
            target = np.einsum("ni,nji->nj", y, ta)
        else:
            th, qh, target = h, q, y
        X, Q = design(th), design(qh)
        axes = []
        for j in (0, 1):
            if task == "tabicl":
                from repeat_tabicl_regression import tabicl_predict

                pick = np.random.default_rng(42).permutation(len(y))[:1024]
                estimates = tabicl_predict(
                    X[pick], target[pick, j], Q, weights, "cpu", 8, query_batch_size=192
                )
            elif task == "tabdpt":
                from tabdpt import (
                    TabDPTRegressor,
                    distribution_mean,
                    distribution_median,
                )
                import torch

                torch.set_num_threads(2)
                m = TabDPTRegressor(
                    model_weight_path=str(weights),
                    device="cpu",
                    use_flash=False,
                    compile=False,
                    verbose=False,
                )
                m.fit(X, target[:, j])
                pred = m.predict(
                    Q,
                    n_ensembles=8,
                    context_size=min(1536, len(X)),
                    batch_size=384,
                    seed=42,
                    output_type="full",
                )
                estimates = {
                    "median": distribution_median(pred),
                    "mean": distribution_mean(pred),
                }
            elif task == "boosted":
                from catboost import CatBoostRegressor
                from lightgbm import LGBMRegressor
                from xgboost import XGBRegressor

                models = {
                    "cat": CatBoostRegressor(
                        iterations=450,
                        depth=6,
                        loss_function="MAE",
                        thread_count=2,
                        random_seed=42,
                        verbose=False,
                        allow_writing_files=False,
                    ),
                    "lightgbm": LGBMRegressor(
                        n_estimators=400,
                        learning_rate=0.04,
                        num_leaves=20,
                        objective="regression_l1",
                        verbosity=-1,
                        n_jobs=2,
                        random_state=42,
                    ),
                    "xgboost": XGBRegressor(
                        n_estimators=400,
                        max_depth=4,
                        learning_rate=0.04,
                        n_jobs=2,
                        random_state=42,
                    ),
                }
                estimates = {
                    k: m.fit(X, target[:, j]).predict(Q) for k, m in models.items()
                }
            else:
                import torch
                from repeat_kumo_regression import kumo_predict

                torch.set_num_threads(2)
                pick = np.random.default_rng(42).permutation(len(y))[:1024]
                estimates = kumo_predict(
                    X[pick],
                    target[pick, j],
                    Q,
                    weights,
                    size=task.split("_")[1],
                    chunk=160,
                )
            axes.append(estimates)
        for label in axes[0]:
            v = np.c_[axes[0][label], axes[1][label]]
            out[orientation + "/" + task + "/" + label] = (
                restore(v, qa) if orientation == "aligned" else v
            )
    return out


def issue(root, site, task, weights, disjoint=False):
    folder = root / ("separate_families" if disjoint else "banks")
    folder.mkdir(exist_ok=True)
    with np.load(root / f"{site}_inputs.npz") as z:
        for i in sorted(set(z["issue"])):
            file = folder / f"{site}_{task}_{i}.npz"
            if file.exists():
                continue
            h, y, q = examples(z, i, disjoint)
            bank = (
                numeric(h, y, q)
                if task == "numeric"
                else learned(h, y, q, task, weights)
            )
            values = np.stack(list(bank.values()), 1)
            if values.shape != (len(q), len(bank), 2) or not np.isfinite(values).all():
                raise ValueError("Bad motion forecast bank")
            scratch = file.with_suffix(".partial.npz")
            np.savez_compressed(
                scratch,
                ids=z["ids"][
                    (z["issue"] == i)
                    & (~reference_families(z["family"]) if disjoint else True)
                ],
                names=np.array(list(bank)),
                values=values,
                training_episodes=len(y),
                max_input_issue=int(i),
            )
            scratch.rename(file)
            print(site, task, i, len(y), len(q), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=("Rotterdam", "Reading"))
    p.add_argument("task", choices=TASKS)
    p.add_argument("--weights", type=Path)
    p.add_argument("--disjoint", action="store_true")
    a = p.parse_args()
    issue(a.root, a.site, a.task, a.weights, a.disjoint)
