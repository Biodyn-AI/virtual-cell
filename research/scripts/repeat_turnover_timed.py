"""Forecast 24-hour old-label retention using physical time and measured historical genes."""

import argparse
import hashlib
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEV = ("dalian", "munich", "swiss", "dundee")
TEST = ("madrid", "bcell", "monocyte")


def summarize_genes(z, time, truth=None):
    genes = np.array(
        [
            g.strip().upper() if g.strip() else "@" + str(i)
            for g, i in zip(z["gene"], z["ids"])
        ]
    )
    early = z["early"]
    role = z["anchor"]
    observed = z["late_cal"]
    if np.isfinite(observed[~role]).any():
        raise ValueError("Disclosed query in local calibration")
    if truth is not None:
        if not np.array_equal(z["ids"], truth["ids"]):
            raise ValueError("Archive identity mismatch")
        observed = np.where(role[:, None], observed, truth["late"])
    keys, inv = np.unique(genes, return_inverse=True)
    physical = np.isfinite(early).any(0)
    if not physical.any():
        raise ValueError("No early physical observations")
    # Take the within-gene median of duplicate accessions before averaging biological samples.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e = np.full((len(keys), int(physical.sum())), np.nan)
        late = np.full((len(keys), observed.shape[1]), np.nan)
        r = np.zeros(len(keys), bool)
        for i, k in enumerate(keys):
            idx = inv == i
            if len(set(role[idx])) > 1:
                raise ValueError(f"Gene {k} spans local roles")
            r[i] = role[np.flatnonzero(idx)[0]]
            e[i] = np.nanmedian(early[idx][:, physical], axis=0)
            late[i] = np.nanmedian(observed[idx], axis=0)
        known = np.nanmean(late, axis=1)
    if not np.isfinite(e).any(1).all():
        raise ValueError("Missing entire early gene")
    return dict(gene=keys, time=time, anchor=r, early=e, late=known, late_physical=late)


def ranks(x):
    return (rankdata(x) - 0.5) / len(x)


def safe_logit(x):
    return logit(np.clip(x, 0.0001, 0.9999))


def features(target, archives):
    e = target["early"]
    t = target["time"]
    q = np.nanmean(e, axis=1)
    q6 = q ** (6 / t)
    single = q ** (24 / t)
    n = np.isfinite(e).sum(1)
    # First five columns are named by position also in the control predictors below.
    raw = [
        q,
        np.nanstd(e, axis=1),
        n / e.shape[1],
        q6,
        single,
        ranks(q6),
        np.nanmedian(e, 1),
        n,
    ]
    matched = []
    for site, reference in archives.items():
        a = np.nanmean(reference["early"], 1) ** (6 / reference["time"])
        b = reference["late"]
        valid = np.isfinite(b) & ~np.char.startswith(reference["gene"], "@")
        if not valid.any():
            continue
        lookup = {k: i for i, k in enumerate(reference["gene"]) if valid[i]}
        idx = np.array([lookup.get(k, -1) for k in target["gene"]])
        ok = idx >= 0
        p = np.full((len(idx), 5), np.nan)
        ai, bi = a[idx[ok]], b[idx[ok]]
        p[ok, 0] = ai
        p[ok, 1] = bi
        p[ok, 2] = expit(safe_logit(bi) + safe_logit(q6[ok]) - safe_logit(ai))
        # Effective time exponent is gene- and study-specific and shrinks toward four for weak measurements.
        exponent = np.clip(
            np.log(np.clip(bi, 0.001, 0.999)) / np.log(np.clip(ai, 0.001, 0.999)),
            0.1,
            16,
        )
        p[ok, 3] = q6[ok] ** exponent
        r = np.full(len(b), np.nan)
        r[valid] = ranks(b[valid])
        p[ok, 4] = r[idx[ok]]
        difference = np.mean(
            abs(
                np.quantile(a, np.linspace(0.1, 0.9, 9))
                - np.quantile(q6, np.linspace(0.1, 0.9, 9))
            )
        )
        matched.append((difference, site, p))
    if not matched:
        raise ValueError("At least one independent source required")
    matched.sort(key=lambda v: (v[0], v[1]))
    projection = np.stack([m[2] for m in matched], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(5):
            col = projection[:, :, j]
            raw.extend([np.nanmedian(col, axis=1), np.nanstd(col, axis=1)])
    raw.append(np.isfinite(projection[:, :, 1]).sum(1))
    # Cap four public human source slots, ordered solely by closeness of their early distribution.
    for i in range(4):
        p = (
            projection[:, i]
            if i < projection.shape[1]
            else np.full((len(q), 5), np.nan)
        )
        raw.extend(p.T)
    x = np.column_stack(raw)
    return np.c_[np.nan_to_num(x, nan=-2.0), ~np.isfinite(x)], projection


def fit_transport(x, projection, y, fit, query):
    from sklearn.isotonic import IsotonicRegression

    good = fit & np.isfinite(y)
    if good.sum() < 4:
        raise ValueError("Too few independent calibration genes")
    q = x[:, 0]
    iso = IsotonicRegression(out_of_bounds="clip").fit(q[good], y[good])
    baseline = iso.predict(q)
    out = {
        "single_rate": x[query, 4],
        "early_carry": q[query],
        "isotonic": baseline[query],
        "constant": np.full(query.sum(), np.median(y[good])),
    }
    corrected = []
    for j in range(projection.shape[1]):
        p = projection[:, j]
        use = good & np.isfinite(p).all(1)
        if use.sum() < 4:
            continue
        qt = np.quantile(y[use], np.nan_to_num(p[:, 4], nan=0.5))
        observed = np.isfinite(p[:, 0])
        transformed = np.c_[p[:, 1:4], qt, q, x[:, 3:6], x[:, 1:3], q - p[:, 0]]
        model = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        model.fit(transformed[use], y[use] - qt[use])
        pred = np.full(len(x), np.nan)
        pred[observed] = np.clip(
            qt[observed] + model.predict(transformed[observed]), 0, 1
        )
        corrected.append(pred)
        for tag, v in [
            ("archive", p[:, 1]),
            ("odds", p[:, 2]),
            ("exponent", p[:, 3]),
            ("rank", qt),
            ("calibrated", pred),
        ]:
            out[f"source_{j+1}/{tag}"] = np.where(observed, v, baseline)[query]
    if corrected:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            transport = np.nanmedian(np.stack(corrected), axis=0)
        fallback = ~np.isfinite(transport)
        transport[fallback] = baseline[fallback]
    else:
        transport = baseline
    out["transport"] = transport[query]
    return out


def physical_controls(q, y, fit, query, early_hour):
    from scipy.special import gammaln

    ratio = 24 / early_hour

    def offset(v, bg):
        return np.minimum(
            v, bg + (1 - bg) * np.maximum((v - bg) / (1 - bg), 0) ** ratio
        )

    def mixture(v, k):
        # The rth moment of a beta-distributed surviving fraction also accepts noninteger time ratios.
        a = np.clip(v, 1e-8, 1) * k
        return np.exp(gammaln(a + ratio) - gammaln(a) + gammaln(k) - gammaln(k + ratio))

    out = {
        "kinetic/5pct_background": offset(q[query], 0.05),
        "kinetic/mixture8": mixture(q[query], 8),
    }
    for label, fn, grid in [
        ("background", offset, np.linspace(0, 0.35, 71)),
        ("mixture", mixture, np.geomspace(0.1, 128, 71)),
        ("power", np.power, np.geomspace(0.5, 10, 101)),
    ]:
        selected = min(grid, key=lambda v: np.mean(abs(fn(q[fit], v) - y[fit])))
        out["kinetic/local_" + label] = fn(q[query], selected)
    return out


def choose_weight(y, first, second):
    # A finite calibration sample estimates the local convex weight; shrink it toward equality.
    grid = np.linspace(0, 1, 21)
    errors = np.mean(
        abs(y[:, None] - (first[:, None] * grid + second[:, None] * (1 - grid))), 0
    )
    best = grid[np.isclose(errors, errors.min(), rtol=0, atol=1e-12)].mean()
    return (0.5 * 40 + len(y) * best) / (40 + len(y))


def materialize(root, hist, external, site):
    def read(s, allow_query):
        folder = hist if s in DEV[:2] else external if s in DEV else root
        t = 7 if s in ("bcell", "monocyte") else 6
        with np.load(folder / f"{s}_local.npz") as z:
            if allow_query:
                with np.load(folder / f"{s}_truth.npz") as truth:
                    return summarize_genes(z, t, truth)
            return summarize_genes(z, t)

    target = read(site, False)
    archives = {s: read(s, True) for s in DEV if s != site}
    x, projection = features(target, archives)
    known = target["anchor"] & np.isfinite(target["late"])
    # Stable gene folds support meta-learning weights without seeing receiving query outcomes.
    folds = np.array(
        [
            int.from_bytes(
                hashlib.sha256(("timed-turnover-oof/" + s).encode()).digest()[:8], "big"
            )
            % 4
            for s in target["gene"]
        ]
    )
    folder = root / "features"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / f"{site}.npz",
        ids=target["gene"],
        x=x,
        projection=projection,
        y=target["late"],
        role=target["anchor"],
        fit=known,
        folds=folds,
        time=target["time"],
    )
    print(
        site,
        len(target["gene"]),
        int(known.sum()),
        int((~target["anchor"]).sum()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hist", type=Path)
    p.add_argument("external", type=Path)
    p.add_argument("sites", nargs="+", choices=(*DEV, *TEST))
    a = p.parse_args()
    for site in a.sites:
        materialize(a.root, a.hist, a.external, site)
