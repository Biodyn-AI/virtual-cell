"""Use measured drug curves and four recipient sentinels to transfer human drug sensitivity."""

import argparse
import hashlib
import io
import sys
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scipy.linalg import solve

OFFSETS = np.linspace(-2.0, 2.0, 33)


def activity_shift(curves, shifts):
    """Integrate a shifted Hill curve over the fixed pDose range [4,10]."""
    potency = curves[..., 1, None]
    bottom = np.clip(curves[..., 2, None], 0.0, 1.0)
    slope = np.log(10.0) * np.clip(curves[..., 3, None], 0.015, 6.0)

    def activity(p):
        return bottom + (1 - bottom) * (
            np.logaddexp(0, slope * (10 - p)) - np.logaddexp(0, slope * (4 - p))
        ) / (6 * slope)

    difference = activity(potency + shifts) - activity(potency)
    observed = np.isfinite(difference)
    return np.divide(
        np.nansum(difference, axis=2),
        observed.sum(2),
        out=np.full(difference.shape[:2] + (len(shifts),), np.nan),
        where=observed.sum(2) > 0,
    )


def best_exposure(baseline, measured, shifted, pilots, shifts):
    differences = np.abs(
        measured[:, :, None] - (baseline[:, pilots, None] + shifted[:, pilots, :])
    )
    return np.argmin(
        np.nanmean(differences, axis=1) + 0.004 * shifts[None, :] ** 2, axis=1
    )


def standardized(x, train):
    center = np.nanmedian(x[train], axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    dev = np.nanstd(x[train], axis=0)
    width = np.where(np.isfinite(dev), np.maximum(dev, 0.015), 1.0)
    return np.clip(np.nan_to_num((x - center) / width), -8.0, 8.0)


def regress(k, c, y, penalty):
    estimate = np.empty((len(c), y.shape[1]))
    for j, col in enumerate(y.T):
        good = np.isfinite(col)
        center = np.median(col[good])
        gram = k[np.ix_(good, good)].copy()
        gram.flat[:: len(gram) + 1] += penalty
        coef = solve(gram, col[good] - center, assume_a="pos")
        estimate[:, j] = center + c[:, good] @ coef
    return estimate


def linear(x, t, q, y, penalty):
    return regress(x[t] @ x[t].T / x.shape[1], x[q] @ x[t].T / x.shape[1], y, penalty)


def bank(curves, y, measured, tissue, t, q, pilots):
    z = curves[..., 0]
    h = y[t]
    direct = np.empty_like(y, dtype=float)
    full = np.empty_like(direct)
    all_rows = np.arange(len(y))
    for j in range(y.shape[1]):
        features = standardized(z[:, j], t)
        design = np.c_[features, ~np.isfinite(z[:, j])]
        direct[:, j] = linear(design, t, all_rows, h[:, j : j + 1], 0.5)[:, 0]
        per_curve = standardized(curves[:, j].reshape(len(y), -1), t)
        full[:, j] = linear(
            np.c_[per_curve, ~np.isfinite(z[:, j])], t, all_rows, h[:, j : j + 1], 1.0
        )[:, 0]
    source_feat = np.c_[
        standardized(z.reshape(len(y), -1), t), ~np.isfinite(z.reshape(len(y), -1))
    ]
    pilot_feat = standardized(measured, t)
    labels = np.unique(tissue[t])
    lineage = tissue[:, None] == labels[None, :]
    combined = np.c_[
        source_feat / np.sqrt(source_feat.shape[1]), pilot_feat / 2, lineage * 0.65
    ]
    # The per-drug baseline already uses same-cell, same-drug physical observations.
    rem = h - direct[t]
    history = np.nanmedian(h, axis=0)
    result = {
        "historical_median": np.broadcast_to(history, (len(q), len(history))).copy(),
        "direct_auc": direct[q],
        "direct_full_curve": full[q],
    }
    for i, source in enumerate(("ctrp", "gdsc1", "gdsc2")):
        raw = curves[q, :, i, 0]
        result[source + "_copy"] = np.where(np.isfinite(raw), raw, history)
    result["pilot_ridge"] = linear(np.c_[pilot_feat, lineage], t, q, h, 1.0)
    k = combined[t] @ combined[t].T
    c = combined[q] @ combined[t].T
    for p in (0.2, 2.0, 10.0):
        result[f"combined_ridge_{p}"] = regress(k, c, h, p)
        result[f"residual_ridge_{p}"] = direct[q] + regress(k, c, rem, p)
    dist = np.maximum(
        0,
        (combined[t] ** 2).sum(1)[:, None] + (combined[t] ** 2).sum(1)[None, :] - 2 * k,
    )
    qdist = np.maximum(
        0,
        (combined[q] ** 2).sum(1)[:, None] + (combined[t] ** 2).sum(1)[None, :] - 2 * c,
    )
    result["residual_kernel"] = direct[q] + regress(
        np.exp(-dist / 4), np.exp(-qdist / 4), rem, 0.5
    )
    forest = ExtraTreesRegressor(
        n_estimators=120,
        min_samples_leaf=4,
        max_features=0.65,
        random_state=29003,
        n_jobs=1,
    )
    target = np.where(np.isfinite(rem), rem, np.nanmedian(rem, axis=0))
    result["residual_trees"] = direct[q] + forest.fit(combined[t], target).predict(
        combined[q]
    )

    residual = measured - direct[:, pilots]
    rfeat = standardized(residual, t)
    for penalty in (0.25, 3.0, 15.0):
        result[f"sentinel_residual_{penalty}"] = direct[q] + linear(
            rfeat, t, q, rem, penalty
        )
    offset = np.nanmedian(residual, axis=1)
    result["uniform_offset"] = direct[q] + offset[q, None]
    scale = np.maximum(np.nanstd(rem, axis=0), 0.015)
    amplitude = np.nanmedian(residual / scale[pilots], axis=1)
    result["variable_offset"] = direct[q] + amplitude[q, None] * scale[None, :]
    delta = activity_shift(curves, OFFSETS)
    typical = np.nanmedian(delta[t], axis=0)
    delta = np.where(np.isfinite(delta), delta, np.nan_to_num(typical))
    shift_index = best_exposure(direct, measured, delta, pilots, OFFSETS)
    motion = delta[
        np.arange(len(y))[:, None], np.arange(y.shape[1])[None, :], shift_index[:, None]
    ]
    result["common_potency"] = direct[q] + motion[q]
    # Removing a common change in potency leaves chemical-specific sentinel deviations.
    specific = residual - motion[:, pilots]
    result["potency_residual"] = (
        direct[q]
        + motion[q]
        + linear(standardized(specific, t), t, q, rem - motion[t], 3.0)
    )
    return {k: np.clip(v, 0.0, 1.0) for k, v in result.items()}


def learn_blend(truth, general, physical):
    grid = np.linspace(0, 1, 21)
    losses = np.array(
        [
            np.nanmean(np.abs(truth - (general + w * (physical - general))), axis=0)
            for w in grid
        ]
    )
    per = grid[losses.argmin(axis=0)]
    pooled = grid[np.argmin(np.mean(losses, axis=1))]
    return 0.5 * per + 0.5 * pooled


def train(bundle, swap=False):
    curves = bundle["curves"].astype(float)
    y = bundle["observed_train"].astype(float)
    pilots = bundle["pilot_indices"]
    h = np.flatnonzero(bundle["training"])
    q = np.flatnonzero(~bundle["training"])
    z = bundle["pilot_observed"].astype(float)
    tissue = bundle["tissues"]
    ids = bundle["families"]
    fold = np.array(
        [int(hashlib.sha256(i.encode()).hexdigest()[:10], 16) % 4 for i in ids[h]]
    )
    oof = {}
    for i in range(4):
        t = h[fold != i]
        val = h[fold == i]
        preds = bank(curves, y, z, tissue, t, val, pilots)
        for k, v in preds.items():
            oof.setdefault(k, np.full_like(y, np.nan))[val] = v
    if swap:
        # Keep a cell's physical source results and change only its receiving pilots.
        order = np.argsort(
            np.array(
                [
                    hashlib.sha256((i + "/pilot_check").encode()).hexdigest()
                    for i in ids[q]
                ]
            )
        )
        for label in np.unique(tissue[q]):
            i = q[order[tissue[q][order] == label]]
            if len(i) > 1:
                z[i] = z[np.roll(i, 1)]
    preds = bank(curves, y, z, tissue, h, q, pilots)
    generic = [k for k in preds if k not in ("common_potency", "potency_residual")]
    hist = y[h].copy()
    hist[~bundle["score_mask"][h]] = np.nan
    # Pilot drugs are context only. Their receiving values have been excluded from all method comparisons.
    keep = ~np.isin(np.arange(y.shape[1]), pilots)

    def generic_mix(bank_dict, indexes):
        cols = np.arange(len(indexes))
        return np.stack([bank_dict[g] for g in generic])[indexes, :, cols].T

    risks = np.array([np.nanmean(abs(hist - oof[k][h]), axis=0) for k in generic])
    risks[:, ~keep] = 0.0
    best = np.argmin(risks, axis=0)
    # Stabilize component selection by averaging the three strongest historical specialists.
    order = np.argsort(risks, axis=0)[:3]
    for k, j in (("generic_cv", best),):
        oof[k] = generic_mix(oof, j)
        preds[k] = generic_mix(preds, j)
    oof["generic_top3"] = np.mean([generic_mix(oof, j) for j in order], axis=0)
    preds["generic_top3"] = np.mean([generic_mix(preds, j) for j in order], axis=0)
    cvbase = oof["generic_top3"][h]
    querybase = preds["generic_top3"]
    preds["equal_physical_mix"] = 0.5 * (querybase + preds["potency_residual"])
    for k, comp in (
        ("calibrated_potency", "potency_residual"),
        ("calibrated_offset", "variable_offset"),
        ("calibrated_residual", "sentinel_residual_3.0"),
    ):
        weights = np.zeros(y.shape[1])
        weights[keep] = learn_blend(
            hist[:, keep], cvbase[:, keep], oof[comp][h][:, keep]
        )
        preds[k] = querybase + weights * (preds[comp] - querybase)
    return preds


def forecast(bundle):
    # Expected warnings appear for an absent source screen or in-sample pilot slots.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*(All-NaN|Mean of empty slice|Degrees of freedom|invalid value encountered in logaddexp).*",
            category=RuntimeWarning,
        )
        pred = train(bundle)
        swapped = train(bundle, swap=True)
    mask = ~bundle["training"]
    return dict(
        names=np.array(list(pred)),
        values=np.array(list(pred.values()), dtype="f4"),
        swapped=swapped["calibrated_potency"].astype("f4"),
        families=bundle["families"][mask],
        models=bundle["models"][mask],
        tissues=bundle["tissues"][mask],
        drugs=bundle["drug_ids"],
        eligible=bundle["score_mask"][mask],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs")
    p.add_argument("output")
    a = p.parse_args()
    with np.load(
        io.BytesIO(sys.stdin.buffer.read()) if a.inputs == "-" else a.inputs
    ) as f:
        pred = forecast(dict(f))
    if a.output == "-":
        stream = io.BytesIO()
        np.savez_compressed(stream, **pred)
        sys.stdout.buffer.write(stream.getvalue())
    else:
        np.savez_compressed(a.output, **pred)
