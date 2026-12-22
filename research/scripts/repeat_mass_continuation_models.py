"""Compare a physical tracking-hazard model and equal-input probability forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer

ENDPOINTS = ("original", "position")
SETTINGS = [
    (scope, penalty, blend)
    for scope in ("motion", "all")
    for penalty in (0.01, 0.1, 1.0)
    for blend in (False, True)
]


def weights(rows):
    groups = ["site", "date", "drug", "well"]
    w = np.ones(len(rows))
    for i in range(1, len(groups)):
        w /= (
            rows.groupby(groups[:i], sort=False)[groups[i]]
            .transform("nunique")
            .to_numpy()
        )
    w /= rows.groupby(groups, sort=False)["id"].transform("size").to_numpy()
    return w / w.mean()


def measurements(frame):
    z = pd.DataFrame(index=frame.index)
    t = frame[[f"time{i}" for i in range(5)]].to_numpy(float)
    m = np.log2(frame[[f"mass{i}" for i in range(5)]].to_numpy(float))
    a = np.log2(frame[[f"area{i}" for i in range(5)]].to_numpy(float))
    xx = frame[[f"x{i}" for i in range(5)]].to_numpy(float)
    yy = frame[[f"y{i}" for i in range(5)]].to_numpy(float)
    dt = np.diff(t, axis=1)
    dx = np.diff(xx, axis=1)
    dy = np.diff(yy, axis=1)
    step = np.hypot(dx, dy)
    step_h = np.where(np.isfinite(step), dt, np.nan)
    path = np.nansum(step, axis=1)
    time = np.nansum(step_h, axis=1)
    speed = np.divide(path, time, out=np.full(len(z), np.nan), where=time > 0)
    z["absolute_clock"] = np.log1p(frame.decision_hours)
    z["age"] = frame.landmark
    z["log_dose"] = np.log1p(frame.dose_uM)
    z["Utah"] = (frame.site == "Utah").astype(int)
    z["docetaxel"] = (frame.drug == "docetaxel").astype(int)
    base = list(z.columns)
    for i in range(5):
        z[f"elapsed_{i}"] = t[:, i]
        z[f"mass_{i}"] = m[:, i]
        z[f"area_{i}"] = a[:, i]
        z[f"density_{i}"] = m[:, i] - a[:, i]
    for i in range(4):
        z[f"dx_{i}"] = dx[:, i]
        z[f"dy_{i}"] = dy[:, i]
    z["path_speed"] = np.log1p(speed)
    z["path_turning"] = np.log1p(
        np.maximum(0, path - np.hypot(xx[:, -1] - xx[:, 0], yy[:, -1] - yy[:, 0]))
    )
    z["link_error"] = 1 - frame.recent_matching_fraction
    z["nearby_objects"] = np.log1p(frame.neighbors_40um)
    z["inverse_separation"] = np.log1p(30 / (1 + frame.nearest_um))
    z["speed_over_spacing"] = np.log1p(speed / (1 + frame.nearest_um))
    z["link_checks"] = frame.recent_link_checks
    z["mass_volatility"] = np.nan_to_num(abs(np.diff(m, axis=1)), nan=0).max(1)
    z["area_volatility"] = np.nan_to_num(abs(np.diff(a, axis=1)), nan=0).max(1)
    z["density_change"] = abs((m[:, -1] - a[:, -1]) - (m[:, 0] - a[:, 0]))
    z["missing_history"] = (~np.isfinite(m + a + xx + yy)).sum(1)
    groups = {
        "motion": ["path_speed", "path_turning", "link_error"],
        "crowding": ["nearby_objects", "inverse_separation", "speed_over_spacing"],
        "optical": [
            "mass_volatility",
            "area_volatility",
            "density_change",
            "missing_history",
        ],
    }
    return z, base, groups


def prepare(train, query):
    a, base, groups = measurements(train)
    b = measurements(query)[0]
    median = a.median().fillna(0)
    missing = a.isna().any()
    extra = [k for k in a.columns if missing[k]]
    for label in extra:
        a[label + "_missing"] = a[label].isna().astype(int)
        b[label + "_missing"] = b[label].isna().astype(int)
    a = a.fillna(median)
    b = b.fillna(median)
    geom = {
        k
        for k in a
        if k.startswith(
            ("dx_", "dy_", "path_", "speed_", "link_", "nearby_", "inverse_sep")
        )
    }
    return a, b, base, groups, [k for k in a if k not in geom]


def field_chance(train, query, w):
    p = np.empty(len(query))
    clock = train.decision_hours.to_numpy()
    seen = train.field_imaged.to_numpy()
    for site in query.site.unique():
        take = train.site.to_numpy() == site
        out = query.site.to_numpy() == site
        model = IsotonicRegression(
            increasing=False, out_of_bounds="clip", y_min=0, y_max=1
        ).fit(clock[take], seen[take], sample_weight=w[take])
        prior = (np.dot(w[take], seen[take]) + 0.5) / (w[take].sum() + 1)
        p[out] = (
            0.98 * model.predict(query.decision_hours.to_numpy()[out]) + 0.02 * prior
        )
    return p


def positive_hazard(context, risk, target, w, qcontext, qrisk, penalty):
    # Four-hour no-loss probability under a nonnegative baseline and contextual hazard.
    # The derivative is for the event-or-retention Bernoulli likelihood, not a time-to-death fit.
    x = np.column_stack([context, risk])
    q = np.column_stack([qcontext, qrisk])
    w = w / w.sum()
    target = np.asarray(target)

    def evaluate(theta):
        h = np.exp(np.clip(x @ theta, -15, 6))
        log_fall = np.log(-np.expm1(-h))
        den = np.expm1(np.minimum(h, 40))
        loss = w @ (target * h - (1 - target) * log_fall) + 0.5 * penalty * np.dot(
            theta[1:], theta[1:]
        )
        grad = x.T @ (w * (target * h - (1 - target) * h / den))
        grad[1:] += penalty * theta[1:]
        return loss, grad

    init = np.zeros(x.shape[1])
    init[0] = np.log(-np.log(np.clip(w @ target, 0.02, 0.98)))
    bounds = [(-5, 5)] * context.shape[1] + [(0, 5)] * risk.shape[1]
    fit = minimize(
        evaluate,
        init,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 125},
    )
    if not np.isfinite(fit.fun):
        raise ValueError("Nonfinite calibrated retention risk")
    return np.exp(-np.exp(np.clip(q @ fit.x, -15, 6)))


def probabilities(model, x, y, w, z):
    if len(np.unique(y)) < 2:
        return np.full(len(z), (np.dot(w, y) + 0.5) / (w.sum() + 1))
    model.fit(x, y, sample_weight=w / w.mean())
    return model.predict_proba(z)[:, 1]


def balanced_score(truth, p, w):
    return float(np.average((p - truth) ** 2, weights=w))


def key(s, p, b):
    return f"physical/{s}/penalty_{p}/" + ("half_logistic" if b else "product")


def physical(train, query, target, extras=False, selected=None):
    a, b, base, groups, small = prepare(train, query)
    w = weights(train)
    field = field_chance(train, query, w)
    keep = train.field_imaged.to_numpy() == 1
    scaler = StandardScaler().fit(a, sample_weight=w)
    x = pd.DataFrame(scaler.transform(a), columns=a.columns)
    z = pd.DataFrame(scaler.transform(b), columns=b.columns)
    context = [
        "absolute_clock",
        "age",
        "Utah",
        "docetaxel",
        "log_dose",
        "mass_4",
        "area_4",
    ]
    c = np.column_stack([np.ones(len(x)), x[context]])
    qc = np.column_stack([np.ones(len(z)), z[context]])
    y = train[target].to_numpy()
    direct = probabilities(LogisticRegression(C=0.1, max_iter=400), x, y, w, z)
    field_w = w[keep]
    out = {"supervised/full_logistic_0.1": direct}
    for scope, penalty, blend in SETTINGS:
        if blend:
            continue
        members = groups["motion"] if scope == "motion" else sum(groups.values(), [])
        conditional = positive_hazard(
            c[keep], x.loc[keep, members], y[keep], field_w, qc, z[members], penalty
        )
        product = field * conditional
        out[key(scope, penalty, False)] = product
        out[key(scope, penalty, True)] = (product + direct) / 2
        if extras and selected is not None and (scope, penalty) == selected[:2]:
            transform = lambda v: (v + direct) / 2 if selected[2] else v
            out["ablation/without_field"] = transform(conditional)
            for group in groups:
                kept = [k for k in members if k not in groups[group]]
                alt = positive_hazard(
                    c[keep], x.loc[keep, kept], y[keep], field_w, qc, z[kept], penalty
                )
                out["ablation/without_" + group] = transform(field * alt)
    if extras:
        out.update(controls(train, query, target, a, b, x, z, small, w, field))
    return out


def controls(train, query, target, a, b, x, z, small, w, field):
    y = train[target].to_numpy()
    keep = train.field_imaged.to_numpy() == 1
    out = {"carry_forward_positive": np.ones(len(query)), "estimated_field_only": field}
    loc = np.zeros(len(query))
    byprev = np.zeros(len(query))
    prev_missing = train[[f"mass{i}" for i in range(4)]].isna().any(axis=1).to_numpy()
    missing = query[[f"mass{i}" for i in range(4)]].isna().any(axis=1).to_numpy()
    for site in query.site.unique():
        i = train.site.to_numpy() == site
        j = query.site.to_numpy() == site
        loc[j] = np.average(y[i], weights=w[i])
        for flag in (True, False):
            g = i & (prev_missing == flag)
            byprev[j & (missing == flag)] = (
                np.average(y[g], weights=w[g]) if g.any() else loc[j][0]
            )
    out["site_prevalence"] = loc
    out["prior_gaps_by_site"] = byprev
    masks = {
        "clock": ["Utah", "absolute_clock"],
        "age": ["Utah", "age"],
        "mass": ["Utah", "mass_4"],
        "mass_clock": ["Utah", "absolute_clock", "mass_4"],
        "reduced": small,
        "full": list(x),
    }
    for name, cols in masks.items():
        for c in (0.1, 1.0):
            out[f"logistic/{name}/{c}"] = probabilities(
                LogisticRegression(C=c, max_iter=500), x[cols], y, w, z[cols]
            )
    subset = [
        "absolute_clock",
        "age",
        "mass_4",
        "area_4",
        "path_speed",
        "inverse_separation",
        "mass_volatility",
    ]
    basis = SplineTransformer(n_knots=4, degree=2, include_bias=False).fit(x[subset])
    xx = np.column_stack((x, basis.transform(x[subset])))
    zz = np.column_stack((z, basis.transform(z[subset])))
    for c in (0.1, 1.0):
        out[f"spline/{c}"] = probabilities(
            LogisticRegression(C=c, max_iter=600), xx, y, w, zz
        )
    for rep, cols in (("full", list(a)), ("reduced", small)):
        for leaf in (12, 40):
            for method, ctor in [
                ("forest", RandomForestClassifier),
                ("extra_trees", ExtraTreesClassifier),
            ]:
                fitted = ctor(
                    n_estimators=96,
                    min_samples_leaf=leaf,
                    max_features=0.8,
                    random_state=42,
                    n_jobs=1,
                )
                out[f"{method}/{rep}/{leaf}"] = probabilities(
                    fitted, a[cols], y, w, b[cols]
                )
            hist = lambda: HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=leaf,
                learning_rate=0.05,
                l2_regularization=1,
                random_state=42,
            )
            out[f"hist/{rep}/{leaf}"] = probabilities(hist(), a[cols], y, w, b[cols])
            out[f"hist_two_part/{rep}/{leaf}"] = field * probabilities(
                hist(), a.loc[keep, cols], y[keep], w[keep], b[cols]
            )
    old = ["Utah", "age", "absolute_clock", *[f"mass_{i}" for i in range(5)]]
    for clock in (True, False):
        cols = [k for k in old if clock or k != "absolute_clock"]
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=7, max_iter=80, l2_regularization=1, random_state=42
        )
        out[f"previous_observability/clock_{int(clock)}"] = probabilities(
            model, a[cols], y, w, b[cols]
        )
    return out


def train(root):
    early = pd.read_csv(root / "source/early.csv")
    cal = pd.read_csv(root / "source/calibration.csv")
    days = sorted(cal.date.unique())
    loss = {key(*s): {} for s in SETTINGS}
    for day in days:
        learn = cal[cal.date != day].reset_index(drop=True)
        test = cal[(cal.date == day) & (cal.landmark == 8)].reset_index(drop=True)
        if not len(test):
            raise ValueError("Missing eight-hour calibration landmark")
        predictions = physical(learn, test, "original")
        w = weights(test)
        for k, r in loss.items():
            r[day] = balanced_score(test.original, predictions[k], w)
    selected = min(SETTINGS, key=lambda s: np.mean(list(loss[key(*s)].values())))
    banks = []
    for endpoint in ENDPOINTS:
        names = None
        all_methods = {}
        for source, label in (
            (cal, "all_landmarks"),
            (cal[cal.landmark == 8].reset_index(drop=True), "at_eight"),
        ):
            vals = physical(source, early, endpoint, True, selected)
            all_methods.update({label + "/" + k: p for k, p in vals.items()})
        names = list(all_methods)
        banks.append(np.stack([all_methods[k] for k in names]))
    dest = root / "parts"
    dest.mkdir(exist_ok=True)
    name = "all_landmarks/" + key(*selected)
    values = np.stack(banks, axis=2)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite classical forecast")
    np.savez_compressed(
        dest / "classical.npz",
        ids=early.id.to_numpy(dtype=str),
        names=names,
        probs=values,
        targets=ENDPOINTS,
    )
    (root / "selection.json").write_text(
        json.dumps(
            {
                "nominee": name,
                "fold_loss": loss,
                "dates": days,
                "classical_count": len(names),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(name, len(names), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    train(cli.parse_args().root)
