"""Deploy the unchanged reduced-channel alignment stack, and independently fit prespecified secondary stacks."""

import argparse
import io
import json
import sys
import warnings
import numpy as np
from scipy.optimize import minimize
from repeat_painting import mixed, combine
from repeat_painting_alignment import fold_roles
from repeat_painting_alignment_nuclear import estimate, nucleus_bank


def squared_stack(bank, y):
    names = sorted(bank)
    x = np.stack([bank[k].ravel() for k in names])
    yy = y.ravel()
    scale = max(np.var(yy), 1e-8)
    gram = x @ x.T / (len(yy) * scale) + 0.001 * np.eye(len(names))
    cross = x @ yy / (len(yy) * scale)

    def objective(w):
        h = gram @ w
        return float(w @ h - 2 * w @ cross), 2 * (h - cross)

    sol = minimize(
        objective,
        np.full(len(names), 1 / len(names)),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(names),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    w = sol.x.clip(0)
    w /= w.sum()
    return dict(zip(names, w.tolist()))


def secondary(oof, y, estimate_full, global_w):
    by_feature = []
    for j in range(y.shape[1]):
        by_feature.append(
            mixed({n: v[:, j : j + 1] for n, v in oof.items()}, y[:, j : j + 1])
        )
    pred = np.stack(
        [
            sum(weight * estimate_full[k][:, j] for k, weight in w.items())
            for j, w in enumerate(by_feature)
        ],
        1,
    )
    w = squared_stack(oof, y)
    best = min(oof, key=lambda k: float(abs(oof[k] - y).mean()))
    out = {
        "feature_specific_stack": pred,
        "half_global_feature_stack": 0.5 * (pred + combine(estimate_full, global_w)),
        "squared_error_stack": combine(estimate_full, w),
        "single_anchor_cv_best": estimate_full[best],
    }
    return out, dict(coordinate_weights=by_feature, squared_weights=w, single=best)


def execute(z, receivers, donor, practical_only=False):
    a = z["anchor"]
    ids = z["ids"]
    if len(set(ids)) != len(ids):
        raise ValueError("Chemical identifier repeated")
    raw_d = np.nanmean(z[f"profile{donor}"], axis=0)
    coord_d = np.nan_to_num(np.nanmean(z[f"coords{donor}"], axis=0))
    out = {}
    for site in receivers:
        raw = z[f"profile{site}"]
        nn = z[f"nuclei{site}"]
        cc = z[f"coords{site}"]
        if np.isfinite(raw[:, ~a]).any():
            raise ValueError("Held cell-body outcomes in input")
        n = np.nanmean(nn, axis=0)
        c = np.nanmean(cc, axis=0)
        y = np.full((len(ids), 8), np.nan)
        y[a] = np.nanmean(raw[:, a, :8], axis=0)
        groups = z[f"plates{site}"][np.argmax(np.isfinite(cc).all(2), axis=0)]
        usable = (
            np.isfinite(raw_d).all(1) & np.isfinite(n).all(1) & np.isfinite(c).all(1)
        )
        cal = a & usable & np.isfinite(y).all(1)
        held = ~a & usable
        d = np.c_[raw_d, c, c**2, coord_d]
        # This is the exact numerical estimator from the first study. The donor
        # and receiver accessions are the only fields changed for deployment.
        est, params = estimate(
            d[cal],
            n[cal],
            groups[cal],
            y[cal],
            d[held],
            n[held],
            groups[held],
            ids[cal],
        )
        if practical_only:
            out[f"ids{site}"] = ids[held]
            out[f"values{site}"] = est["alignment_stack"].astype("f4")
            out[f"anchors{site}"] = ids[cal]
            out[f"features{site}"] = z["features"][:8]
            continue
        dc, nc, gc, yc = d[cal], n[cal], groups[cal], y[cal]
        fold = fold_roles(ids[cal])
        oof = {}
        for i in range(5):
            valid = fold == i
            for k, v in nucleus_bank(
                dc[~valid],
                nc[~valid],
                gc[~valid],
                yc[~valid],
                dc[valid],
                nc[valid],
                gc[valid],
            ).items():
                oof.setdefault(k, np.empty_like(yc))[valid] = v
        more, parameters = secondary(oof, yc, est, params["weights"])
        est.update(more)
        params["alternatives"] = parameters
        keys = sorted(est)
        values = np.stack([est[k] for k in keys], axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite confirmation prediction")
        out[f"labels{site}"] = np.array(keys)
        out[f"ids{site}"] = ids[held]
        out[f"anchors{site}"] = ids[cal]
        out[f"values{site}"] = values.astype("f4")
        out[f"settings{site}"] = np.array(json.dumps(params))
        print(site, len(keys), cal.sum(), held.sum(), file=sys.stderr, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor", required=True, type=int)
    p.add_argument("--receivers", required=True, nargs="+", type=int)
    p.add_argument(
        "--deploy-only",
        action="store_true",
        help="Return only compound IDs, outcome features and the nominated forecasts.",
    )
    a = p.parse_args()
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = execute(z, a.receivers, a.donor, a.deploy_only)
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    sys.stdout.buffer.write(b.getvalue())
