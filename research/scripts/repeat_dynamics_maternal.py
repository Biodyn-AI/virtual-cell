"""Refit a familial clock on a separate experimental repeat and predict division."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from repeat_dynamics_model import (
    make_clock,
    direct_features,
    clock_bank,
    clock_probability,
)
from repeat_dynamics_maternal_data import extended_visits
from repeat_dynamics_study import group_weights, mixture, sha


def maternal_scale(measured, median, beta):
    observed = np.asarray(measured)
    centered = np.where(
        np.isfinite(observed), np.log(np.maximum(observed, 1.0) / median), 0.0
    )
    return np.exp(beta * np.clip(centered, -1.5, 1.5))


def maternal_fit(pairs):
    mom = pairs[:, 4]
    recorded = mom[np.isfinite(mom) & (mom > 0)]
    center = float(np.median(recorded)) if len(recorded) else 22.0
    times = pairs[:, [0, 2]].ravel()
    event = pairs[:, [1, 3]].astype(bool).ravel()
    keep = times > 0
    t = np.log(times[keep])
    event = event[keep]
    cov = np.log(maternal_scale(np.repeat(mom, 2)[keep], center, 1))

    def cost(v):
        base, sd, beta = v
        z = (t - base - beta * cov) / sd
        likelihood = np.where(event, 0.5 * z * z + np.log(sd), -log_ndtr(-z))
        return float(likelihood.sum() + 8 * beta**2)

    beta = minimize(
        cost,
        [np.log(25), 0.5, 0.1],
        method="L-BFGS-B",
        bounds=[(np.log(3), np.log(180)), (0.15, 1.5), (-1, 1)],
    ).x[2]
    adjusted = pairs[:, :4].copy()
    factor = maternal_scale(mom, center, beta)
    adjusted[:, 0] /= factor
    adjusted[:, 2] /= factor
    return center, beta, make_clock(adjusted), make_clock(pairs[:, :4])


def family_features(x, fit):
    center, beta, conditional, base = fit
    m = x[:, 2]
    scale = maternal_scale(m, center, beta)
    age, sis = x[:, :2].T
    cdf, _, r = conditional
    sub = lambda t: cdf(t, 0.6)
    kin = clock_probability(sub, age / scale, sis / scale, r, 6 / scale)
    marginal = clock_probability(sub, age / scale, sis / scale, 0.0, 6 / scale)
    no_mother = clock_probability(lambda t: base[0](t, 0.6), age, sis, base[2])
    raw = direct_features(x[:, :2], base)
    z = np.log(maternal_scale(m, center, 1))
    generic = np.column_stack(
        (raw, z, np.isfinite(m), z * raw[:, 0], z * raw[:, 2], marginal)
    )
    return generic, dict(
        maternal_clock=kin,
        no_mother_clock=no_mother,
        independent_clock=marginal,
        age_only=clock_bank(x[:, :2], base)["age_only"],
    )


def training_set(group, pairs):
    x, y, index = extended_visits(pairs)
    take = np.isfinite(y)
    return x[take], y[take], group[index[take, 0]]


def historical_features(folder):
    studies = []
    for file, names in [
        ("development.npz", ("min", "clemson")),
        ("maternal_development.npz", ("hct", "tet")),
    ]:
        with np.load(folder / file) as z:
            for n in names:
                group = z[n + "_id"][:, 1]
                p = z[n + "_pairs"]
                if p.shape[1] == 4:
                    p = np.c_[p, np.full(len(p), np.nan)]
                if len(p) > 6000:
                    families = sorted(
                        set(group), key=lambda q: hashlib.sha256(q.encode()).digest()
                    )[:5000]
                    take = np.isin(group, families)
                    group = group[take]
                    p = p[take]
                fit = maternal_fit(p)
                x, y, g = training_set(group, p)
                zt, _ = family_features(x, fit)
                studies.append((zt, y, group_weights(g)))
    return (
        np.vstack([v[0] for v in studies]),
        np.concatenate([v[1] for v in studies]),
        np.concatenate([v[2] / len(studies) for v in studies]),
    )


def classify(z, y, w, q):
    methods = ["logistic", "forest", "boosted", "neighbors"]
    if np.unique(y).size < 2:
        rate = (np.sum(y) + 0.5) / (len(y) + 1)
        return {k: np.full(len(q), rate) for k in methods}
    # Manual weighted scaling avoids numerical cancellation for constant features.
    w = w / w.sum()
    mu = w @ z
    sd = np.sqrt(w @ ((z - mu) ** 2))
    q = (q - mu) / np.maximum(0.05, sd)
    z = (z - mu) / np.maximum(0.05, sd)
    w = w * len(w)
    out = {}
    for name, obj in [
        ("logistic", LogisticRegression(C=0.25, max_iter=400)),
        (
            "forest",
            ExtraTreesClassifier(
                n_estimators=32,
                min_samples_leaf=15,
                max_features=0.8,
                random_state=295,
                n_jobs=1,
            ),
        ),
        (
            "boosted",
            HistGradientBoostingClassifier(
                max_iter=50,
                max_leaf_nodes=12,
                min_samples_leaf=25,
                l2_regularization=1,
                random_state=295,
            ),
        ),
    ]:
        obj.fit(z, y, sample_weight=w)
        out[name] = obj.predict_proba(q)[:, 1]
    from sklearn.neighbors import NearestNeighbors

    cols = [0, 2, 4, 5, 9, 11, 12]
    nn = NearestNeighbors(n_neighbors=min(48, len(y))).fit(z[:, cols])
    ii = nn.kneighbors(q[:, cols], return_distance=False)
    out["neighbors"] = (y[ii] * w[ii]).sum(1) / w[ii].sum(1)
    return out


def base_bank(history, groups, pairs, query):
    fit = maternal_fit(pairs)
    x, y, g = training_set(groups, pairs)
    z, _ = family_features(x, fit)
    q, bank = family_features(query, fit)
    w = group_weights(g)
    hx, hy, hw = history
    for name, xx, yy, ww in [
        ("local", z, y, w),
        ("pooled", np.vstack((hx, z)), np.r_[hy, y], np.r_[hw, w]),
    ]:
        other = classify(xx, yy, ww, q)
        bank.update({name + "_" + k: v for k, v in other.items()})
    return bank


def calibrated(history, groups, pairs, query):
    families = sorted(
        set(groups),
        key=lambda q: hashlib.sha256(("maternal-v1/" + q).encode()).digest(),
    )
    if len(families) < 6:
        raise ValueError("Fewer than six calibration families")
    lookup = {g: i % 3 for i, g in enumerate(families)}
    split = np.array([lookup[g] for g in groups])
    pieces = []
    ys = []
    family = []
    for fold in range(3):
        valid = split == fold
        x, y, g = training_set(groups[valid], pairs[valid])
        if not len(y):
            continue
        pieces.append(base_bank(history, groups[~valid], pairs[~valid], x))
        ys.append(y)
        family.append(g)
    y = np.concatenate(ys)
    g = np.concatenate(family)
    w = group_weights(g)
    oof = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    bank = base_bank(history, groups, pairs, query)
    generic = [
        k for k in bank if k.startswith(("local_", "pooled_")) or k == "age_only"
    ]
    general = mixture(np.column_stack([oof[k] for k in generic]), y, w)
    gcv = np.column_stack([oof[k] for k in generic]) @ general
    direct = np.column_stack([bank[k] for k in generic]) @ general
    delta = oof["maternal_clock"] - gcv
    opt = np.clip(
        np.sum(w * delta * (y - gcv)) / max(np.sum(w * delta**2), 1e-12), 0, 1
    )
    n = len(set(g))
    chosen = (opt * n + 0.5 * 12) / (n + 12)
    model = (1 - chosen) * direct + chosen * bank["maternal_clock"]
    best = min(oof, key=lambda k: float(w @ ((oof[k] - y) ** 2)))
    bank.update(
        generic_stack=direct,
        historical_selector=bank[best],
        equal_mix=0.5 * (direct + bank["maternal_clock"]),
        candidate=model,
        ablate_mother=(1 - chosen) * direct + chosen * bank["no_mother_clock"],
        ablate_sister=(1 - chosen) * direct + chosen * bank["independent_clock"],
    )
    return bank, dict(
        selected=best,
        kinetic_weight=float(chosen),
        generic=dict(zip(generic, general.tolist())),
    )


def freeze(folder):
    history = historical_features(folder)
    cohort = json.loads((folder / "maternal_cohorts.json").read_text())
    out = {}
    for panel in cohort:
        inputs = folder / f"maternal_{panel}_inputs.npz"
        output = folder / f"maternal_{panel}_forecasts.npz"
        with np.load(inputs) as d:
            if set(d["cal_id"][:, 0]) & set(d["rep"]) or set(d["cal_id"][:, 1]) & set(
                d["groups"]
            ):
                raise ValueError("Recording or pedigree shared across the split")
            bank, rule = calibrated(history, d["cal_id"][:, 1], d["cal_pairs"], d["x"])
            if not all(np.isfinite(v).all() for v in bank.values()):
                raise ValueError("Missing forecast")
            np.savez_compressed(
                output,
                keys=d["keys"],
                methods=np.array(list(bank)),
                probabilities=np.stack(list(bank.values())).astype("f4"),
            )
        out[panel] = dict(inputs=sha(inputs), forecasts=sha(output), rule=rule)
        print(panel, "frozen", flush=True)
    (folder / "maternal_seal.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    freeze(args.folder)
