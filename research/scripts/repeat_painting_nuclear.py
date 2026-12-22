"""Estimate unmeasured cell shape using a donor assay and matched receiver nuclei."""

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from repeat_painting import (
    standard,
    diag_fit,
    apply_diag,
    robust_change,
    mixed,
    combine,
)


def plate_fit(x, y, groups, prior, xt, gt, prior_t, strength, robust=False):
    """Estimate a plate-specific correction to an existing lab-wide predictor."""
    ans = prior_t.copy()
    gt = np.asarray(gt)
    for group in np.unique(gt):
        ii = groups == group
        jj = gt == group
        if ii.sum() < 3:
            continue
        if robust:
            ans[jj] += robust_change(x[ii], (y - prior)[ii], xt[jj], strength)
        else:
            model = Ridge(alpha=strength).fit(x[ii], (y - prior)[ii])
            # Shrink the ordinary unpenalized ridge intercept for small plates.
            correction = model.predict(xt[jj])
            correction -= model.intercept_ * 4 / (4 + ii.sum())
            ans[jj] += correction
    return ans


def model_bank(d, n, g, y, dt, nt, gt):
    f = y.shape[1]
    dc, ds = standard(d)
    nc, ns = standard(n)
    xd = np.clip((d - dc) / ds, -18, 18)
    td = np.clip((dt - dc) / ds, -18, 18)
    xn = np.clip((n - nc) / ns, -18, 18)
    tn = np.clip((nt - nc) / ns, -18, 18)
    full = np.c_[xd, xn]
    test = np.c_[td, tn]
    p = {
        "source_body": dt[:, :f],
        "receiving_nucleus": nt,
        "no_change": np.zeros_like(nt),
        "anchor_median": np.broadcast_to(np.median(y, axis=0), nt.shape),
    }
    for a in (2.0, 32.0, 200.0):
        ridge = Ridge(alpha=a).fit(full, y)
        p[f"pooled_ridge_{a}"] = ridge.predict(test)
        p[f"plate_ridge_{a}"] = plate_fit(
            full, y, g, ridge.predict(full), test, gt, p[f"pooled_ridge_{a}"], a
        )
        p[f"nucleus_only_{a}"] = Ridge(alpha=a).fit(xn, y).predict(tn)
        p[f"donor_only_{a}"] = Ridge(alpha=a).fit(xd, y).predict(td)
    for components in (4, 8):
        p[f"pls_{components}"] = (
            PLSRegression(n_components=components, max_iter=400)
            .fit(full, y)
            .predict(test)
        )
    apply = diag_fit(d[:, :f], y)
    c = apply_diag(d[:, :f], apply)
    ct = apply_diag(dt[:, :f], apply)
    p["diagonal_source"] = ct
    # Nuclear deviations from the response expected at the new site are an observed
    # measure of how the current well differs from a reference well with this treatment.
    nuc = diag_fit(d[:, f:], n)
    delta = n - apply_diag(d[:, f:], nuc)
    delta_t = nt - apply_diag(dt[:, f:], nuc)
    dc2, ds2 = standard(delta)
    change = np.clip((delta - dc2) / ds2, -18, 18)
    change_t = np.clip((delta_t - dc2) / ds2, -18, 18)
    p["paired_delta"] = ct + delta_t
    residual_ridge = Ridge(alpha=15).fit(np.c_[xd, change], y - c)
    p["residual_ridge"] = ct + residual_ridge.predict(np.c_[td, change_t])
    p["diagonal_delta"] = np.stack(
        [
            ct[:, j]
            + Ridge(alpha=10)
            .fit(change[:, [j]], (y - c)[:, j])
            .predict(change_t[:, [j]])
            for j in range(f)
        ],
        1,
    )
    # Competing trees receive explicit plate indicators and both measured modalities.
    all_groups = np.unique(np.r_[g, gt])
    hot = g[:, None] == all_groups
    hot_t = gt[:, None] == all_groups
    for leaf in (4, 16):
        model = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=leaf,
            max_features=0.8,
            n_jobs=2,
            random_state=1982,
        )
        p[f"trees_{leaf}"] = model.fit(np.c_[full, hot], y).predict(np.c_[test, hot_t])
    hgb = []
    for target in y.T:
        model = HistGradientBoostingRegressor(
            max_iter=70,
            max_leaf_nodes=15,
            min_samples_leaf=16,
            l2_regularization=3,
            early_stopping=False,
            random_state=3004,
        )
        hgb.append(model.fit(np.c_[full, hot], target).predict(np.c_[test, hot_t]))
    p["boosting"] = np.stack(hgb, 1)
    # Shared and within-plate corrections use the same physical deviations, reducing
    # the number of slopes that a single calibration plate must identify on its own.
    z = np.c_[xd, change, np.maximum(change, 0)]
    zt = np.c_[td, change_t, np.maximum(change_t, 0)]
    together = np.concatenate([z, zt])
    models = {}
    for reg in (12.0, 80.0):
        r = robust_change(z, y - c, together, reg)
        local, local_t = c + r[: len(y)], ct + r[len(y) :]
        p[f"no_plate_{reg}"] = local_t
        for shrink in (12.0, 64.0, 240.0):
            models[f"nuclear_coupled_{reg}_{shrink}"] = plate_fit(
                z, y, g, local, zt, gt, local_t, shrink, True
            )
    p["no_receiving_nuclei"] = plate_fit(xd, y, g, c, td, gt, ct, 64, True)
    # Generic robust plate calibration with inputs in their original concatenated coordinate system.
    r = robust_change(full, y, np.concatenate([full, test]), 24)
    p["generic_robust_plate"] = plate_fit(
        full, y, g, r[: len(y)], test, gt, r[len(y) :], 64, True
    )
    return p, models


def estimate_nuclei(d, n, g, y, dt, nt, gt):
    folds = np.random.default_rng(654).permutation(len(y)) % 4
    oof = {}
    components = {}
    for f in range(4):
        h = folds == f
        p, m = model_bank(d[~h], n[~h], g[~h], y[~h], d[h], n[h], g[h])
        for dest, bank in [(oof, p), (components, m)]:
            for k, v in bank.items():
                dest.setdefault(k, np.zeros_like(y))[h] = v
    generic_weights = mixed(
        {
            k: v
            for k, v in oof.items()
            if not k.startswith("no_plate") and k != "no_receiving_nuclei"
        },
        y,
    )
    components["generic_stack"] = combine(oof, generic_weights)
    weights = mixed(components, y)
    p, m = model_bank(d, n, g, y, dt, nt, gt)
    p["generic_stack"] = combine(p, generic_weights)
    m["generic_stack"] = p["generic_stack"]
    p["coupled_shape"] = combine(m, weights)
    p.update({k: v for k, v in m.items() if k.startswith("nuclear_coupled_")})
    return p, dict(generic=generic_weights, coupled=weights)
