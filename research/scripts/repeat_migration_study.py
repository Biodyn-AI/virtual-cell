"""Cross-fit only in Karolinska, seal forecasts, and evaluate two independent acquisitions."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from repeat_migration import methods, length


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def observation_weights(ids):
    # Each operator–experiment gets equal mass, then its condition, its technical
    # replicate, its tracks and its repeated training landmarks.
    w = np.ones(len(ids))
    for cols in ([1, 2], [1, 2, 4], [1, 2, 4, 3], [1, 2, 4, 3, 5]):
        key = ids[:, cols]
        _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        if len(cols) == 2:
            w = 1 / counts[inv]
        else:
            oldkey = key[:, :-1]
            parents, pi = np.unique(oldkey, axis=0, return_inverse=True)
            unique_pairs = np.unique(np.c_[pi, inv], axis=0)
            siblings = np.bincount(unique_pairs[:, 0])
            # Redistribute each parent's current total weight equally to its children.
            parent_mass = np.bincount(pi, weights=w)
            w = parent_mass[pi] / siblings[pi] / counts[inv]
    return w / w.mean()


def mixture(options, y, w):
    x = np.stack(list(options.values()), axis=1)

    def objective(a):
        e = (x * a[None, :, None]).sum(1) - y
        d = np.sqrt((e * e).sum(1) + 1e-8)
        return (
            w @ d / w.sum() + 0.0005 * (a @ a),
            np.einsum("nd,nkd,n->k", e, x, w / d) / w.sum() + 0.001 * a,
        )

    fit = minimize(
        objective,
        np.ones(x.shape[1]) / x.shape[1],
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * x.shape[1],
        constraints=[{"type": "eq", "fun": lambda a: a.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    wfit = np.maximum(0, fit.x)
    wfit /= wfit.sum()
    return dict(zip(options, wfit.tolist()))


def blend(pred, w):
    return sum(v * pred[k] for k, v in w.items())


def fit_payload(stream, target_scale=None):
    npz = np.load(stream)
    x, y, ids = (npz[n] for n in ("x1", "y1", "ids1"))
    w = observation_weights(ids)
    if target_scale is not None:
        target_scale = np.asarray(target_scale, float)
        if (
            target_scale.shape != (len(y),)
            or not np.isfinite(target_scale).all()
            or np.any(target_scale <= 0)
        ):
            raise ValueError("Invalid training displacement scaling")
    # Stacking and model choice target native spatial errors even if a model uses normalized coordinates.
    validation_y = y if target_scale is None else y / target_scale[:, None]
    cv = {}
    for person in np.unique(ids[:, 1]):
        test = ids[:, 1] == person
        preds = methods(
            x[~test], y[~test], w[~test], ids[~test, 4], x[test], ids[test, 4]
        )
        for k, v in preds.items():
            cv.setdefault(k, np.zeros_like(y))[test] = (
                v if target_scale is None else v / target_scale[test, None]
            )
    generic = [k for k in cv if not k.startswith("coupled_") and k != "no_nucleus"]
    basic_weights = mixture({k: cv[k] for k in generic}, validation_y, w)
    cv["standard_stack"] = blend(cv, basic_weights)
    # Select a coupled estimator and its reliance on the conventional panel by
    # held-operator performance at the development laboratory only.
    penkeys = [k for k in cv if k.startswith("coupled_all_")]
    model_weights = mixture(
        {k: cv[k] for k in penkeys + ["standard_stack"]}, validation_y, w
    )
    candidate = blend(cv, model_weights)
    motion_weights = mixture(
        {k: cv[k] for k in cv if k.startswith("coupled_motion_")}, validation_y, w
    )
    chosen = min(
        generic,
        key=lambda k: float(np.average(length(cv[k] - validation_y), weights=w)),
    )
    xt = np.concatenate([npz["x2"], npz["x3"]])
    ct = np.concatenate([npz["ids2"][:, 4], npz["ids3"][:, 4]])
    pred = methods(x, y, w, ids[:, 4], xt, ct)
    pred["standard_stack"] = blend(pred, basic_weights)
    pred["pathway_coupling"] = blend(pred, model_weights)
    pred["without_morphology"] = blend(pred, motion_weights)
    pred["development_best"] = pred[chosen]
    ref = {
        "generic_stack": basic_weights,
        "coupling_weights": model_weights,
        "motion_weights": motion_weights,
        "best_development_comparator": chosen,
        "development_error": {
            k: float(np.average(length(v - validation_y), weights=w))
            for k, v in cv.items()
        },
        "coupling_development_error": float(
            np.average(length(candidate - validation_y), weights=w)
        ),
    }
    stored = {
        "parameters": np.frombuffer(json.dumps(ref).encode(), dtype=np.uint8),
        "methods": np.array(sorted(pred)),
    }
    start = 0
    for lab in (2, 3):
        ii = npz[f"ids{lab}"]
        stored[f"ids{lab}"] = ii
        stored[f"pred{lab}"] = np.stack(
            [pred[k][start : start + len(ii)] for k in stored["methods"]], axis=1
        )
        start += len(ii)
    return stored


def freeze(folder):
    with open(folder / "inputs.npz", "rb") as f:
        fit = fit_payload(f)
    np.savez_compressed(folder / "forecasts.npz", **fit)
    seal(folder)


def seal(folder):
    write(
        folder / "seal.json",
        {
            n: digest(folder / n)
            for n in ["inputs.npz", "forecasts.npz", "frozen_plan.md"]
        },
    )


def score(folder):
    for n, h in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / n) != h:
            raise ValueError(n)
    f = np.load(folder / "forecasts.npz")
    truth = np.load(folder / "truth.npz")
    labels = list(f["methods"])
    who = labels.index("pathway_coupling")
    # Hyperparameters of the nominated family belong to that single model family.
    # Standalone variants are reported and additionally assessed in sensitivity.
    other = np.array(
        [
            i
            for i, k in enumerate(labels)
            if not k.startswith("coupled_all_") and i != who
        ]
    )
    all_other = np.delete(np.arange(len(labels)), who)
    out = {}
    for lab in (2, 3):
        ids = f[f"ids{lab}"]
        y = truth[f"y{lab}"]
        pred = f[f"pred{lab}"]
        if not np.array_equal(ids, truth[f"ids{lab}"]):
            raise ValueError("Held keys changed")
        ok = np.isfinite(y).all(1)
        ids = ids[ok]
        loss = length(pred[ok] - y[ok, None, :])
        primary_weights = observation_weights(ids)
        fields, inv = np.unique(ids[:, [1, 2, 4, 3]], axis=0, return_inverse=True)
        field_loss = np.array([loss[inv == j].mean(0) for j in range(len(fields))])
        batches, bidx = np.unique(fields[:, :2], axis=0, return_inverse=True)
        batch_loss = np.stack(
            [
                np.mean(
                    [
                        field_loss[(bidx == b) & (fields[:, 2] == s)].mean(0)
                        for s in np.unique(fields[bidx == b, 2])
                    ],
                    axis=0,
                )
                for b in range(len(batches))
            ]
        )
        mean = batch_loss.mean(0)
        if not np.allclose(mean, np.average(loss, axis=0, weights=primary_weights)):
            raise ValueError("Weight hierarchy mismatch")
        win = other[mean[other].argmin()]
        rng = np.random.default_rng(94571)
        draws = batch_loss[rng.integers(len(batches), size=(12000, len(batches)))].mean(
            1
        )
        # Within each batch and condition, sample fields independently at their original size.
        field_draw = np.zeros_like(draws)
        for b in range(len(batches)):
            conditions = np.unique(fields[bidx == b, 2])
            for s in conditions:
                v = field_loss[(bidx == b) & (fields[:, 2] == s)]
                field_draw += v[rng.integers(len(v), size=(len(draws), len(v)))].mean(
                    1
                ) / (len(batches) * len(conditions))

        def ci(series):
            return np.quantile(series, [0.025, 0.975]).tolist()

        out[str(lab)] = dict(
            eligible=len(ok),
            scored=int(ok.sum()),
            missing_target=int((~ok).sum()),
            fields=len(fields),
            batches=len(batches),
            best=labels[win],
            errors=dict(zip(labels, mean.tolist())),
            gain=float(mean[win] - mean[who]),
            cluster_ci=ci(draws[:, other].min(1) - draws[:, who]),
            two_endpoint_ci97_5=np.quantile(
                draws[:, other].min(1) - draws[:, who], [0.0125, 0.9875]
            ).tolist(),
            fixed_ci=ci(draws[:, win] - draws[:, who]),
            field_ci=ci(field_draw[:, other].min(1) - field_draw[:, who]),
            including_internal_variants_gain=float(mean[all_other].min() - mean[who]),
            including_internal_variants_ci=ci(
                draws[:, all_other].min(1) - draws[:, who]
            ),
            operator_omission={
                str(p): float(
                    batch_loss[batches[:, 0] != p][:, other].mean(0).min()
                    - batch_loss[batches[:, 0] != p, who].mean()
                )
                for p in np.unique(batches[:, 0])
            },
            batch_errors={
                str(tuple(map(int, b))): dict(zip(labels, e.tolist()))
                for b, e in zip(batches, batch_loss)
            },
            condition_errors={
                str(s): dict(
                    zip(labels, field_loss[fields[:, 2] == s].mean(0).tolist())
                )
                for s in np.unique(fields[:, 2])
            },
            note="Coordinate units are those of the source per-frame centroids",
        )
        print(
            lab,
            len(ids),
            labels[win],
            mean[who],
            mean[win],
            out[str(lab)]["cluster_ci"],
        )
    write(folder / "scores.json", out)
    write(folder / "training_fit.json", json.loads(f["parameters"].tobytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "transfer", "seal", "score"])
    p.add_argument("folder", nargs="?", type=Path)
    a = p.parse_args()
    if a.stage == "transfer":
        fitted = fit_payload(io.BytesIO(sys.stdin.buffer.read()))
        np.savez_compressed(sys.stdout.buffer, **fitted)
    else:
        {"freeze": freeze, "seal": seal, "score": score}[a.stage](a.folder)
