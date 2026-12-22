"""Calibrate conditional morphology distributions in a new laboratory using a fixed regressor."""

import argparse
from pathlib import Path
import sys
import numpy as np
from repeat_painting import standard, diag_fit, apply_diag, mixed, combine
from repeat_painting_alignment import fold_roles
from repeat_painting_nuclear_study import finite_mean
from repeat_painting_spatial import stack_by_output, apply_weights, local_outputs
from repeat_tabicl_regression import tabicl_predict


def response_transform(y, prior, kind):
    if kind == "direct":
        return y.copy(), (kind, 0.0, 1.0)
    centered = y - prior if kind == "residual" else y
    location, scale = standard(centered)
    return np.arcsinh((centered - location) / scale), (kind, location, scale)


def restore_response(z, prior, parameters):
    kind, location, scale = parameters
    if kind == "direct":
        return z.copy()
    raw = location + scale * np.sinh(z)
    return raw + prior if kind == "residual" else raw


def components(d, n, x, y, dt, nt, xt, weights, device, ensembles):
    # The donor measurement and the receiving nucleus each supply a same-feature
    # estimate. Preserve their signed baseline when modelling calibration residuals.
    donor_model = diag_fit(d[:, :8], y)
    nuclear_model = diag_fit(n, y)
    prior = 0.5 * (apply_diag(d[:, :8], donor_model) + apply_diag(n, nuclear_model))
    pt = 0.5 * (apply_diag(dt[:, :8], donor_model) + apply_diag(nt, nuclear_model))
    bank = {"paired_reference": pt}
    for kind in ("direct", "compressed", "residual"):
        transformed, pars = response_transform(y, prior, kind)
        predictions = {"median": np.empty_like(pt), "mean": np.empty_like(pt)}
        for j in range(y.shape[1]):
            if np.ptp(transformed[:, j]) < 1e-8:
                estimates = {
                    k: np.full(len(pt), transformed[0, j]) for k in predictions
                }
            else:
                estimates = tabicl_predict(
                    x, transformed[:, j], xt, weights, device, ensembles
                )
            for key, v in estimates.items():
                predictions[key][:, j] = v
        for key, v in predictions.items():
            bank[kind + "_" + key] = restore_response(v, pt, pars)
    return bank


def estimate(z, donor, site, weights, device, ensembles):
    ids, role = z["ids"], z["anchor"]
    y_raw = z[f"profile{site}"]
    if np.isfinite(y_raw[:, ~role]).any():
        raise ValueError("Held cell bodies present")
    y = finite_mean(y_raw)[:, :8]
    d = finite_mean(z[f"profile{donor}"])
    xy = finite_mean(z[f"coords{site}"])
    dxy = np.nan_to_num(finite_mean(z[f"coords{donor}"]))
    n = finite_mean(z[f"nuclei{site}"])
    plates = z[f"plates{site}"]
    assigned = np.isfinite(z[f"coords{site}"]).all(2)
    group = plates[assigned.argmax(0)]
    # Include the experimental layout at both sites and the complete list of
    # receiving plates. No receiver body data for held drugs enter the design.
    x = np.c_[d, n, xy, dxy, assigned.T.astype(float)]
    usable = np.isfinite(x).all(1)
    cal = role & usable & np.isfinite(y).all(1)
    held = ~role & usable
    folds = fold_roles(ids[cal])
    oof = {}
    for fold in [*np.unique(folds), None]:
        train = cal.copy()
        target = held.copy()
        if fold is not None:
            train[cal] = folds != fold
            target[:] = False
            target[cal] = folds == fold
        pred = components(
            d[train],
            n[train],
            x[train],
            y[train],
            d[target],
            n[target],
            x[target],
            weights,
            device,
            ensembles,
        )
        if fold is None:
            break
        for k, v in pred.items():
            oof.setdefault(k, np.empty_like(y[cal]))[folds == fold] = v
        print("completed calibration fold", int(fold), file=sys.stderr, flush=True)
    by_feature = stack_by_output(oof, y[cal])
    base = apply_weights(oof, by_feature)
    tests = apply_weights(pred, by_feature)
    pred["hybrid_uncorrected"] = tests
    pred["global_stack"] = combine(pred, mixed(oof, y[cal]))
    corrected = local_outputs(
        base, tests, y[cal], xy[cal], group[cal], xy[held], group[held], folds
    )
    pred.update({"hybrid_" + k: v for k, v in corrected.items()})
    labels = sorted(pred)
    out = np.stack([pred[k] for k in labels], axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite foundation predictions")
    return {
        f"ids{site}": ids[held],
        f"anchors{site}": ids[cal],
        f"labels{site}": np.array(labels),
        f"values{site}": out.astype("f4"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--donor", type=int, required=True)
    parser.add_argument("--site", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ensembles", type=int, default=8)
    a = parser.parse_args()
    with np.load(a.inputs) as z:
        np.savez_compressed(
            sys.stdout.buffer,
            **estimate(z, a.donor, a.site, a.weights, a.device, a.ensembles),
        )
