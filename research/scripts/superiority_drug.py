"""Fit comparable bounded, lineage-aware drug response forecasts using only historical screens."""

import argparse
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy import special
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor

from multitask_drug import (
    base_forecasts,
    blend_weights,
    checksum,
    correct_offset,
    hash_id,
    historical_inputs,
    historical_logit_offset,
    mean_rank,
)


def encode(x, tissue, q, new_tissue, context, interactions):
    train, new = historical_inputs(x, q)
    if not context:
        return train, new
    levels = np.unique(tissue)
    a = (tissue[:, None] == levels).astype(float)
    b = (new_tissue[:, None] == levels).astype(float)
    if interactions:
        return (
            np.column_stack(
                (train, a, np.median(train, axis=1)[:, None] * a, np.maximum(train, 0))
            ),
            np.column_stack(
                (new, b, np.median(new, axis=1)[:, None] * b, np.maximum(new, 0))
            ),
        )
    return np.column_stack((train, a)), np.column_stack((new, b))


def transform(y, link):
    return special.logit(np.clip(y, 1e-4, 1.0 - 1e-4)) if link == "logit" else y


def ridge_panel(x, outcomes, new, penalty, link, robust):
    """IRLS for smooth, median-oriented historical regressions, with per-target missingness."""
    x = np.column_stack((np.ones(len(x)), x))
    new = np.column_stack((np.ones(len(new)), new))
    reg = np.diag(np.r_[1e-8, penalty])
    columns = x.shape[1]
    products = (x[:, :, None] * x[:, None, :]).reshape(len(x), columns**2)
    y = transform(outcomes, link)
    forecast = np.empty((len(new), y.shape[1]))
    for begin in range(0, y.shape[1], 96):
        part = y[:, begin : begin + 96]
        mask = np.isfinite(part)
        values = np.nan_to_num(part)
        weights = mask.astype(float)
        for iteration in range(5 if robust else 1):
            gram = (weights.T @ products).reshape(-1, columns, columns) + reg
            rhs = ((values * weights).T @ x)[:, :, None]
            coef = np.linalg.solve(gram, rhs)[:, :, 0]
            if robust and iteration < 4:
                err = part - x @ coef.T
                scale = np.maximum(np.nanmedian(abs(err), axis=0) * 0.35, 1e-5)
                weights = np.where(
                    mask, 1 / np.sqrt(1 + (np.nan_to_num(err) / scale) ** 2), 0
                )
                weights *= mask.sum(axis=0) / np.maximum(weights.sum(axis=0), 1e-8)
        forecast[:, begin : begin + 96] = new @ coef.T
    return special.expit(forecast) if link == "logit" else forecast


def stratified_weights(predictions, outcomes):
    stack = np.stack(list(predictions.values()))
    overall = blend_weights(stack, outcomes)
    variability = np.nanstd(outcomes, axis=0)
    order = np.argsort(variability, kind="stable")
    weights = np.broadcast_to(
        overall[:, None], (len(overall), outcomes.shape[1])
    ).copy()
    for group in np.array_split(order, 3):
        if len(group) >= 2:
            local = blend_weights(stack[:, :, group], outcomes[:, group])
            weights[:, group] = 0.5 * (overall + local)[:, None]
    return weights


def expanded(x, y, tissue, group, q, new_tissue):
    bank = base_forecasts(x, y, tissue, group, q, new_tissue, bounded=True)
    for context, interact in [(True, False), (True, True), (False, False)]:
        a, b = encode(x, tissue, q, new_tissue, context, interact)
        name = ("tissue_curve" if interact else "tissue_joint") if context else "pilot"
        for strength in (4.0, 32.0, 128.0) if context and not interact else (32.0,):
            penalty = np.repeat(strength, a.shape[1])
            penalty[x.shape[1] : x.shape[1] + len(set(tissue))] = 4.0
            for link in ("raw", "logit"):
                for robust in (False, True) if context and not interact else (True,):
                    model = (
                        f"{name}_{link}_{'robust' if robust else 'ridge'}_{strength:g}"
                    )
                    bank[model] = ridge_panel(a, y, b, penalty, link, robust)
        if context and not interact:
            # Give the strongest conventional nonlinear competitors the same lineage information.
            pair = cdist(a, a, "sqeuclidean")
            other = cdist(b, a, "sqeuclidean")
            bandwidth = max(np.median(pair[np.triu_indices(len(a), 1)]), 1e-8)
            equal = (tissue[:, None] == tissue[None, :]).astype(float)
            test_equal = (new_tissue[:, None] == tissue[None, :]).astype(float)
            for identity_share in (0.25, 1.0):
                kernel = np.exp(-pair / bandwidth) + identity_share * equal
                test_kernel = np.exp(-other / bandwidth) + identity_share * test_equal
                for alpha in (0.3, 1.5):
                    median = np.nanmedian(y, axis=0)
                    fill = np.where(np.isfinite(y), y, median)
                    bank[f"tissue_kernel_{identity_share:g}_{alpha:g}"] = (
                        median
                        + test_kernel
                        @ np.linalg.solve(
                            kernel + np.eye(len(a)) * alpha, fill - median
                        )
                    )
            filled = np.where(np.isfinite(y), y, np.nanmean(y, axis=0))
            for leaf in (2, 8):
                tree = ExtraTreesRegressor(
                    n_estimators=64,
                    min_samples_leaf=leaf,
                    max_features=0.8,
                    random_state=2706,
                    n_jobs=1,
                )
                bank[f"tissue_trees_{leaf}"] = tree.fit(a, filled).predict(b)
    return bank


def learned_bank(h, q):
    x, y, t, g = h["X"], h["Y"], h["tissues"], h["patients"]
    if len(set(g)) != len(g) or set(g) & set(q["patients"]):
        raise ValueError("Receiving patients overlap training")
    folds = np.empty(len(x), int)
    folds[np.argsort([hash_id(z) for z in g])] = np.arange(len(x)) % 4
    oof = {}
    for f in range(4):
        held = folds == f
        part = expanded(x[~held], y[~held], t[~held], g[~held], x[held], t[held])
        for k, v in part.items():
            oof.setdefault(k, np.empty(y.shape, dtype=np.float32))[held] = v
        print("historical fold", f, flush=True, file=sys.stderr)
    bank = expanded(x, y, t, g, q["X"], q["tissues"])
    # Preserve the previously deployed global mixtures in this same-budget comparison.
    old_methods = [
        k
        for k in bank
        if k
        in {
            "median",
            "ridge_1",
            "ridge_16",
            "ridge_96",
            "logit_1",
            "logit_16",
            "logit_96",
            "rbf_0.1",
            "rbf_1",
            "shared_landmark",
        }
        or k.startswith(("knn_", "extratrees_"))
    ]
    old = blend_weights(np.stack([oof[k] for k in old_methods]), y)
    bank["previous_drug_adapted"] = sum(w * bank[k] for w, k in zip(old, old_methods))
    for k in ("shared_logit", "logit_96"):
        v = oof[k]
        adj = np.empty_like(v)
        for f in range(4):
            keep = folds != f
            adj[~keep] = correct_offset(
                v[~keep], historical_logit_offset(y[keep], v[keep])
            )
        bank[k + "_corrected"] = correct_offset(bank[k], historical_logit_offset(y, v))
        oof[k + "_corrected"] = adj
    corrected = ["shared_logit_corrected", "logit_96_corrected"]
    w = blend_weights(np.stack([oof[k] for k in corrected]), y)
    bank["previous_bounded"] = sum(v * bank[k] for v, k in zip(w, corrected))
    simple = [k for k in oof if "robust" not in k and "curve" not in k]
    # The comparison stack gets the same historical, target-stratified weight fitting
    # as the full candidate. The only difference is the extra robust and curved responses.
    weights = {}
    for name, keys in (("conventional_stack", simple), ("robust_stack", list(oof))):
        w = stratified_weights({k: oof[k] for k in keys}, y)
        bank[name] = sum(wi * bank[k] for wi, k in zip(w, keys))
        weights[name] = {k: wi.tolist() for k, wi in zip(keys, w)}
    return {k: np.asarray(v, dtype=np.float32) for k, v in bank.items()}, weights


def fit(history, query, output, stream=False):
    with np.load(history) as h, np.load(query) as q:
        predictions, weights = learned_bank(h, q)
        saved = dict(patients=q["patients"], targets=q["targets"], **predictions)
        # One file carries forecasts and all historical weight choices via SSH stdout.
        saved["weight_json"] = np.array(json.dumps(weights, separators=(",", ":")))
        if stream:
            buf = io.BytesIO()
            np.savez_compressed(buf, **saved)
            sys.stdout.buffer.write(buf.getvalue())
        else:
            np.savez_compressed(output, **saved)


def scoring(folder, partition):
    path = folder / (partition + "_frozen.npz")
    receipt = json.loads((folder / (partition + "_seal.json")).read_text())
    if receipt["forecasts"] != checksum(path):
        raise ValueError("Forecast hash mismatch")
    with (
        np.load(path) as bank,
        np.load(folder / (partition + "_truth.npz")) as measured,
        np.load(folder / (partition + ".npz")) as q,
    ):
        np.testing.assert_array_equal(bank["patients"], measured["patients"])
        np.testing.assert_array_equal(bank["targets"], measured["targets"])
        np.testing.assert_array_equal(q["patients"], bank["patients"])
        y = measured["Y"]
        tissue = q["tissues"]
        keys = [
            k for k in bank.files if k not in ("patients", "targets", "weight_json")
        ]
        estimates = {k: bank[k].astype(float) for k in keys}
        error = np.stack([np.nanmean(abs(v - y), axis=1) for v in estimates.values()])
        keep = np.isfinite(error).all(axis=0)
        if not keep.any():
            raise ValueError("No complete receiving patient")
        error = error[:, keep]
        tissue = tissue[keep]
        y = y[keep]
        center = error.mean(axis=1)
        idx = keys.index("robust_stack")
        competitors = np.arange(len(keys)) != idx
        rng = np.random.default_rng(625)
        n = len(y)
        reps = 5000
        draws = rng.integers(n, size=(reps, n))
        boot = error[:, draws].mean(axis=2)
        levels = np.unique(tissue)
        tissues = np.stack([error[:, tissue == z].mean(axis=1) for z in levels], axis=1)
        td = rng.integers(len(levels), size=(reps, len(levels)))
        tb = tissues[:, td].mean(axis=2)
        matched = estimates["robust_stack"][keep]
        eligible = np.array([(tissue == v).sum() > 1 for v in tissue])
        original = np.nanmean(abs(y - matched), axis=1)[eligible].mean()
        shuffled = []
        for _ in range(999):
            order = np.arange(n)
            for z in levels:
                ix = np.flatnonzero(tissue == z)
                if len(ix) > 1:
                    sh = rng.permutation(ix)
                    order[sh] = np.roll(sh, rng.integers(1, len(ix)))
            shuffled.append(
                np.nanmean(abs(y - matched[order]), axis=1)[eligible].mean()
            )
        metrics = {}
        for i, k in enumerate(keys):
            # For clinical specificity the average rank is across donors within each drug.
            metrics[k] = {
                "mae": float(center[i]),
                "rank": mean_rank(estimates[k][keep], y),
            }
        gain = boot[competitors].min(axis=0) - boot[idx]
        tg = tb[competitors].min(axis=0) - tb[idx]
        best = int(np.argmin(np.where(competitors, center, np.inf)))
        out = dict(
            assessed=n,
            targets=y.shape[1],
            observations=int(np.isfinite(y).sum()),
            tissues=len(levels),
            best=keys[best],
            gain=float(center[best] - center[idx]),
            ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
            tissue_equal_gain=float(
                tissues[competitors].mean(axis=1).min() - tissues[idx].mean()
            ),
            tissue_ci95=np.quantile(tg, [0.025, 0.975]).tolist(),
            within_tissue_swap_cost=float(np.mean(shuffled) - original),
            swap_donors=int(eligible.sum()),
            wins_vs_best=int(np.sum(error[idx] < error[best])),
            scores=metrics,
        )
        (folder / (partition + "_scores.json")).write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )
        print(
            folder.name,
            partition,
            n,
            y.shape[1],
            keys[best],
            center[best],
            center[idx],
            out["ci95"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "score", "seal"))
    p.add_argument("folder", type=Path)
    p.add_argument("--partition", default="test")
    p.add_argument("--stream", action="store_true")
    args = p.parse_args()
    folder = args.folder
    split = args.partition
    if args.action == "fit":
        fit(
            folder / "history.npz",
            folder / (split + ".npz"),
            folder / (split + "_frozen.npz"),
            args.stream,
        )
    elif args.action == "seal":
        path = folder / (split + "_frozen.npz")
        with np.load(path) as f:
            count = len(f.files) - 3
        (folder / (split + "_seal.json")).write_text(
            json.dumps(
                dict(
                    forecasts=checksum(path),
                    inputs=checksum(folder / (split + ".npz")),
                    history=checksum(folder / "history.npz"),
                    methods=count,
                ),
                indent=2,
            )
            + "\n"
        )
    else:
        scoring(folder, split)
