"""Issue a relative-dose DECREASE-inspired comparator on every rich NCI grid."""

import argparse
from pathlib import Path
import numpy as np


def to_viability(growth, ratio):
    return 100 * ratio + growth * np.where(growth < 0, ratio, 1 - ratio)


def to_growth(viability, ratio):
    difference = viability - 100 * ratio
    return difference / np.where(difference < 0, ratio, 1 - ratio)


def partial_matrix(x):
    ratio = x[:, 17] / x[:, 16]
    if np.any((ratio <= 0) | (ratio >= 1)):
        raise ValueError("Invalid vehicle or time-zero reference")
    g = np.full((len(x), 4, 4), np.nan)
    g[:, 1:, 0] = x[:, 10:13]
    g[:, 0, 1:] = x[:, 13:16]
    g[:, 0, 0] = 100.0
    ia, ib = np.unravel_index([0, 1, 2, 3, 5, 6, 7, 8], (3, 3))
    g[:, ia + 1, ib + 1] = x[:, :8]
    v = to_viability(g, ratio[:, None, None])
    if np.any(v[np.isfinite(v)] < -1e-8):
        raise ValueError(
            "The derived viability lies outside the nonnegative factorization domain"
        )
    return np.maximum(v, 0), ratio


def factors(v):
    values = np.nan_to_num(v) / 100
    mask = np.isfinite(v)
    n = len(v)
    rng = np.random.default_rng(42)
    predictions = []
    for i in range(12):
        rank = 2 + i % 2
        w = np.broadcast_to(rng.uniform(0.25, 0.95, (4, rank)), (n, 4, rank)).copy()
        h = np.broadcast_to(rng.uniform(0.25, 0.95, (rank, 4)), (n, rank, 4)).copy()
        for _ in range(100):
            ht = h.transpose(0, 2, 1)
            w *= (values @ ht) / np.maximum(((w @ h) * mask) @ ht + 0.001, 1e-10)
            wt = w.transpose(0, 2, 1)
            h *= (wt @ values) / np.maximum(wt @ ((w @ h) * mask) + 0.001, 1e-10)
        predictions.append((w @ h)[:, 2, 2] * 100)
    return np.median(predictions, axis=0)


def trees(v, ratio_a, ratio_b):
    from xgboost import XGBRegressor

    ai, bi = np.indices((4, 4)).reshape(2, 16)
    mask = np.arange(16) != 10
    model_args = dict(
        learning_rate=0.08,
        n_jobs=1,
        random_state=42,
        objective="reg:squarederror",
        verbosity=0,
        tree_method="hist",
    )
    models = [
        XGBRegressor(n_estimators=n, max_depth=d, **model_args)
        for n, d in ((40, 2), (80, 3))
    ]
    out = []
    for matrix, a, b in zip(v, ratio_a, ratio_b):
        da = np.array([0, 1, 2**a, 2])
        db = np.array([0, 1, 2**b, 2])
        inputs = np.c_[matrix[ai, 0], matrix[0, bi], da[ai], db[bi]]
        y = matrix.ravel()[mask]
        estimates = [m.fit(inputs[mask], y).predict(inputs[~mask])[0] for m in models]
        out.append(np.mean(estimates))
    return np.array(out)


def predict(x):
    v, r = partial_matrix(x)
    nmf = factors(v)
    boost = trees(v, x[:, 8], x[:, 9])
    return {
        "factorization": to_growth(nmf, r),
        "boosting": to_growth(boost, r),
        "ensemble": to_growth((nmf + boost) / 2, r),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.inputs) as z:
        predictions = predict(z["xq"])
        names = ["decrease_adaptation/" + label for label in predictions]
        values = np.column_stack(list(predictions.values()))
        if not np.isfinite(values).all():
            raise ValueError("Invalid estimate")
        scratch = args.output.with_suffix(".partial.npz")
        np.savez_compressed(
            scratch, ids=z["ids"], anchors=z["anchors"], names=names, values=values
        )
        scratch.rename(args.output)
