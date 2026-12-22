"""Six- and two-hour spontaneous division risk in human HeLa tracks with loss to follow-up."""

import argparse
from collections import defaultdict
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.spatial import cKDTree
from scipy.stats import weibull_min

from division_renewal import km_table, km_risk
from fucci_division_forecast import fingerprint
from lineage_clock import load, save
from phase_clock_transfer import liu_cycles

ZIP = "Fluo-N2DL-HeLa.zip"
MOVIES = ("01", "02")
HORIZONS = (12, 4)  # Source time units are half-hour frames.
LAST = 91


def truncate(table, frame):
    return {
        i: (start, min(end, frame), parent) for i, (start, end, parent) in table.items() if start <= frame
    }


def lineage(table):
    children = defaultdict(list)
    for i, (start, stop, parent) in table.items():
        if parent and parent in table and start == table[parent][1] + 1:
            children[parent].append(i)
    events = {p: table[ch[0]][0] for p, ch in children.items() if len(ch) == 2}
    details = {}
    for i, (start, end, parent) in table.items():
        root = i
        while table[root][2] in table:
            root = table[root][2]
        details[i] = {
            "start": start,
            "end": end,
            "parent": parent,
            "event": events.get(i),
            "known_birth": parent in events and start == events[parent],
            "root": root,
        }
    return details


def verdict(r, t, h):
    if r["event"] is not None and t < r["event"] <= t + h:
        return 1, r["event"] - t
    if r["end"] >= t + h:
        return 0, h
    return None, r["end"] - t


def read_table(z, movie):
    path = f"Fluo-N2DL-HeLa/{movie}_GT/TRA/man_track.txt"
    return {i: (a, b, p) for i, a, b, p in (map(int, line.split()) for line in z.read(path).splitlines())}


def patch_features(image, y, x):
    row, col = int(round(y)), int(round(x))
    h, w = image.shape
    y0, y1 = max(0, row - 18), min(h, row + 19)
    x0, x1 = max(0, col - 18), min(w, col + 19)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    rr = (yy - y) ** 2 + (xx - x) ** 2
    pixel = image[y0:y1, x0:x1].astype(float)
    around = (rr >= 14**2) & (rr <= 18**2)
    bg = np.median(pixel[around])
    inside = rr <= 11**2
    sig = np.maximum(0, pixel - bg)
    q90 = np.percentile(pixel[inside], 90)
    spread = np.sqrt((rr[inside] * sig[inside]).sum() / max(sig[inside].sum(), 1.0))
    return np.array(
        [
            np.log1p(max(q90 - bg, 0)),
            np.log((q90 + 1) / (bg + 1)),
            spread,
            np.mean(sig[rr <= 5**2]) / (1 + np.mean(sig[inside])),
        ]
    )


def image_series(z, movie):
    from PIL import Image

    feats = {}
    for t in range(LAST + 1):
        names = (f"Fluo-N2DL-HeLa/{movie}/t{t:03}.tif", f"Fluo-N2DL-HeLa/{movie}_GT/TRA/man_track{t:03}.tif")
        im, lab = [np.asarray(Image.open(io.BytesIO(z.read(n)))) for n in names]
        yy, xx = np.nonzero(lab)
        ids = lab[yy, xx].astype(int)
        count = np.bincount(ids)
        sy = np.bincount(ids, weights=yy)
        sx = np.bincount(ids, weights=xx)
        live = np.flatnonzero(count)
        centers = np.column_stack([sy[live] / count[live], sx[live] / count[live]])
        dist = cKDTree(centers).query(centers, k=2)[0][:, 1]
        for i, (y, x), d in zip(live, centers, dist):
            feats[int(i), t] = np.r_[patch_features(im, y, x), min(100.0, d)]
    return feats


def recent_field(details, t, h, base):
    # Only past intervals with complete last-frame visibility or an event already seen
    # by this decision can contribute. A future reappearance cannot restore a negative.
    if t < h:
        return base
    eligible = [v for v in details.values() if v["start"] <= t - h <= v["end"]]
    ys = [verdict(v, t - h, h)[0] for v in eligible]
    y = [k for k in ys if k is not None]
    return (sum(y) + 0.5) / (len(y) + 1) if y else base


def risk_rows(table, img, h, with_labels, base_rate, latest=LAST):
    d = lineage(table)
    rows = []
    recent = {}
    for i, r in d.items():
        for t in range(r["start"], min(r["end"], latest, LAST - h) + 1, 4):
            if (i, t) not in img:
                raise ValueError("Missing annotated H2B marker")
            if t not in recent:
                recent[t] = recent_field(d, t, h, base_rate)
            now = img[i, t]
            prev = img[i, max(r["start"], t - 4)]
            age = (t - r["start"]) / 2
            mom = d.get(r["parent"])
            mother = (mom["end"] + 1 - mom["start"]) / 2 if r["known_birth"] and mom["known_birth"] else None
            row = {
                "cell": i,
                "root": r["root"],
                "frame": t,
                "age": age,
                "birth": r["known_birth"],
                "mother": mother,
                "image": np.r_[now, now - prev].tolist(),
                "recent": recent[t],
            }
            if with_labels:
                row["y"], row["observed_for"] = verdict(r, t, h)
            rows.append(row)
    return rows


def prevalent_residuals(cycles, rng):
    # For exponential population expansion, the time spent at early cell ages
    # contributes more prevalent cells than equal chronological time at late ages.
    ts = np.asarray(cycles)
    rate = brentq(lambda lam: np.mean(2 * np.exp(-lam * ts)) - 1, 0, 10)
    weights = -np.expm1(-rate * ts)
    selected = rng.choice(ts, len(ts), p=weights / weights.sum())
    age = -np.log1p(-rng.random(len(ts)) * (-np.expm1(-rate * selected))) / rate
    return selected - age


def external_distributions(mat):
    stages = next(s for line, _, s, _ in liu_cycles(mat) if line == "HeLa")
    rng = np.random.default_rng(781)
    n = 200000
    intact = stages.sum(axis=1)
    synthetic = np.sum([rng.choice(stages[:, j], n) for j in range(3)], axis=0)
    return {
        name: {True: times, False: np.sort(prevalent_residuals(rng.choice(times, n), rng))}
        for name, times in (("Liu_whole", np.sort(intact)), ("Liu_stages", np.sort(synthetic)))
    }, float(np.mean(intact))


def donor_durations(d):
    fit = {}
    for born in (False, True):
        r = [v for v in d.values() if v["known_birth"] == born]
        tt = np.array([((v["event"] if v["event"] is not None else v["end"]) - v["start"]) / 2 for v in r])
        ev = np.array([v["event"] is not None for v in r])

        def loss(theta):
            k, s = np.exp(theta)
            return -(
                weibull_min.logpdf(tt[ev], k, scale=s).sum() + weibull_min.logsf(tt[~ev], k, scale=s).sum()
            )

        model = minimize(loss, np.log([2, 20]), bounds=[(-2, 4), (0, 6)], method="L-BFGS-B")
        if not model.success:
            raise ValueError(model.message)
        fit[born] = (km_table(tt, ev), np.exp(model.x))
    return fit


def matrix(rows, kind):
    features = []
    for r in rows:
        a = r["age"]
        b = int(r["birth"])
        x = [
            np.log1p(a),
            np.log1p(a) * b,
            b,
            a / 24.0,
            (a / 24.0) ** 2,
            r["recent"],
            r["mother"] or 0,
            r["mother"] is not None,
        ]
        if kind == "image":
            x = r["image"]
        elif kind == "all":
            x = x + r["image"]
        features.append(x)
    return np.array(features)


def predict(train, test, curves, ext, mean_t, h):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier

    y = np.array([r["y"] for r in train])
    age = np.array([r["age"] for r in test])
    p = {
        "donor_rate": np.full(len(test), np.mean(y)),
        "recent": np.array([r["recent"] for r in test]),
        "Liu_memoryless": np.full(len(test), -np.expm1(-h / 2.0 / mean_t)),
    }
    for k in ("CTC_KM", "CTC_Weibull", *ext):
        p[k] = np.empty(len(test))
    for born in (False, True):
        ix = np.array([r["birth"] == born for r in test])
        a = age[ix]
        km, (shape, scale) = curves[born]
        p["CTC_KM"][ix] = km_risk(a, h / 2, km)
        p["CTC_Weibull"][ix] = -np.expm1(-(((a + h / 2) / scale) ** shape) + (a / scale) ** shape)
        for key, dist in ext.items():
            t = dist[born]
            lo = np.searchsorted(t, a, side="right")
            hi = np.searchsorted(t, a + h / 2, side="right")
            p[key][ix] = np.where(lo < len(t), (hi - lo + 0.5) / (len(t) - lo + 1), p["Liu_memoryless"][ix])
    for kind in ("age", "image", "all"):
        x = matrix(train, kind)
        t = matrix(test, kind)
        sd = np.maximum(x.std(axis=0), 0.05)
        m = x.mean(axis=0)
        x, t = (x - m) / sd, (t - m) / sd
        p[kind + "_logistic"] = LogisticRegression(C=0.2, max_iter=500).fit(x, y).predict_proba(t)[:, 1]
        if kind == "all":
            _, ids = cKDTree(x).query(t, k=min(35, len(x)))
            p["nearest"] = (y[ids].sum(axis=1) + 0.5) / (ids.shape[1] + 1)
            gb = HistGradientBoostingClassifier(
                max_iter=80,
                max_leaf_nodes=7,
                min_samples_leaf=25,
                l2_regularization=3.0,
                early_stopping=False,
                random_state=37,
            )
            p["boost"] = gb.fit(x, y).predict_proba(t)[:, 1]
    return p


def extract_archive(path):
    records = {}
    with ZipFile(path) as z:
        for movie in MOVIES:
            table = read_table(z, movie)
            images = image_series(z, movie)
            records[movie] = {
                "table": [[i, *row] for i, row in sorted(table.items())],
                "features": [[i, t, *v.tolist()] for (i, t), v in sorted(images.items())],
            }
    return {"zip_sha256": fingerprint(path), "movies": records}


def freeze(path, mat):
    ext, mean_t = external_distributions(mat)
    panels = {}
    original = load(path)
    tables = {
        m: {i: (start, end, parent) for i, start, end, parent in panel["table"]}
        for m, panel in original["movies"].items()
    }
    images = {
        m: {(i, t): np.asarray(v) for i, t, *v in panel["features"]}
        for m, panel in original["movies"].items()
    }
    for target, source in zip(MOVIES, MOVIES[::-1]):
        panels[target] = {}
        for h in HORIZONS:
            # The donor early-time prevalence fallback is estimated before attaching labels in the target.
            donor = risk_rows(tables[source], images[source], h, True, 0.1)
            rr = [r for r in donor if r["y"] is not None]
            rate = np.mean([r["y"] for r in rr])
            donor = risk_rows(tables[source], images[source], h, True, rate)
            rr = [r for r in donor if r["y"] is not None]
            rows = risk_rows(tables[target], images[target], h, False, rate)
            pred = predict(rr, rows, donor_durations(lineage(tables[source])), ext, mean_t, h)
            for j, r in enumerate(rows):
                r["prob"] = {k: float(v[j]) for k, v in pred.items()}
            # Verify the features and field rates on a path with every later track row and image omitted.
            for cutoff in (24, 56, 80):
                past = risk_rows(
                    truncate(tables[target], cutoff),
                    {k: v for k, v in images[target].items() if k[1] <= cutoff},
                    h,
                    False,
                    rate,
                    cutoff,
                )
                old = {(r["cell"], r["frame"]): r for r in rows if r["frame"] == cutoff}
                for r in (r for r in past if r["frame"] == cutoff):
                    v = old[r["cell"], r["frame"]]
                    if any(v[k] != r[k] for k in r):
                        raise ValueError("Future-dependent feature at cutoff")
            panels[target][str(h)] = {"donor": source, "rows": rows}
    return {
        "numerical_sha256": fingerprint(path),
        "zip_sha256": original["zip_sha256"],
        "Liu_sha256": fingerprint(mat),
        "panels": panels,
    }


def censor_weights(y, follow, birth, h):
    w = np.zeros(len(y))
    for g in np.unique(birth):
        ids = np.flatnonzero(birth == g)
        surv = 1.0
        for time in range(h + 1):
            at = ids[follow[ids] == time]
            known = at[np.isfinite(y[at])]
            if len(known):
                w[known] = 1 / max(surv, 1.0e-9)
            risk = np.sum(follow[ids] >= time)
            if risk:
                surv *= 1 - np.sum(~np.isfinite(y[at])) / risk
    return w


def evaluate(rows, h):
    from sklearn.metrics import roc_auc_score

    y = np.array([r["y"] if r["y"] is not None else np.nan for r in rows])
    follow = np.array([r["observed_for"] for r in rows])
    good = np.isfinite(y)
    yy = np.nan_to_num(y)
    birth = np.array([r["birth"] for r in rows])
    w = censor_weights(y, follow, birth, h)
    family = np.array([r["root"] for r in rows])
    root, ix, counts = np.unique(family, return_inverse=True, return_counts=True)
    scores = {}
    loss = {}
    for method in rows[0]["prob"]:
        p = np.array([r["prob"][method] for r in rows])
        loss[method] = w * (p - yy) ** 2
        scores[method] = {
            "ipcw_brier": float(loss[method].mean()),
            "known_brier": float(np.mean((p[good] - y[good]) ** 2)),
            "ipcw_auc": (
                float(roc_auc_score(yy[good], p[good], sample_weight=w[good]))
                if len(set(yy[good])) > 1
                else None
            ),
            "exit_as_competing_brier": float(np.mean((p - yy) ** 2)),
        }
    main = "all_logistic"
    best = min((k for k in scores if k != main), key=lambda k: scores[k]["ipcw_brier"])
    rng = np.random.default_rng(245)
    bs = rng.integers(len(root), size=(1400, len(root)))
    intervals = {}
    for other in (best, "age_logistic", "CTC_KM", "Liu_whole"):
        vals = np.bincount(ix, weights=loss[other] - loss[main])
        intervals[other] = np.quantile(vals[bs].sum(axis=1) / counts[bs].sum(axis=1), [0.025, 0.975]).tolist()
    return {
        "cells": len({r["cell"] for r in rows}),
        "families": len(root),
        "decisions": len(rows),
        "positive_decisions": int(yy.sum()),
        "distinct_dividing_cells": len({r["cell"] for r in rows if r["y"] == 1}),
        "censored": int(sum(~good)),
        "ipcw_weight_sum": float(sum(w)),
        "scores": scores,
        "best_alternative": best,
        "main_gain_family_ci95": intervals,
    }


def score(path, frozen):
    if fingerprint(path) != frozen["numerical_sha256"]:
        raise ValueError("Changed numerical inputs")
    original = load(path)
    panels = {}
    for m, sets in frozen["panels"].items():
        table = {i: (a, b, p) for i, a, b, p in original["movies"][m]["table"]}
        d = lineage(table)
        counts = {
            "tracked": len(d),
            "documented_events": sum(v["event"] is not None for v in d.values()),
            "administrative_ends": sum(v["end"] == LAST for v in d.values()),
            "other_losses": sum(v["event"] is None and v["end"] < LAST for v in d.values()),
        }
        hs = {}
        for key, record in sets.items():
            h = int(key)
            rows = []
            for r in record["rows"]:
                y, t = verdict(d[r["cell"]], r["frame"], h)
                rows.append({**r, "y": y, "observed_for": t})
            hs[key] = {
                "all": evaluate(rows, h),
                "observed_birth": evaluate([r for r in rows if r["birth"]], h),
                "unknown_age": evaluate([r for r in rows if not r["birth"]], h),
            }
        panels[m] = {"tracking": counts, "horizon_frames": hs}
    return panels


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("extract", "freeze", "score"))
    p.add_argument("ctc", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--liu", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--sha")
    a = p.parse_args()
    if a.mode == "extract":
        out = extract_archive(a.ctc)
    elif a.mode == "freeze":
        out = freeze(a.ctc, a.liu)
    else:
        if fingerprint(a.frozen) != a.sha:
            p.error("Changed forecast")
        out = {"frozen_sha256": a.sha, "panels": score(a.ctc, load(a.frozen))}
    save(a.output, out)
    print(fingerprint(a.output))
