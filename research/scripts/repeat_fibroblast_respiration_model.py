"""Model between-sample respiratory variation and the reliability of a well's basal rate."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge

SITES = ("Munich", "Columbia")


def context_label(v):
    s = re.sub(r"h\s*fb\s*[-_#]?\s*\d+", "", str(v).lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def well_weights(f):
    frac = np.full(len(f), 1 / f.date.nunique())
    for keys, child in (
        (["date"], "donor"),
        (["date", "donor"], "plate"),
        (["date", "donor", "plate"], "well"),
    ):
        frac /= f.groupby(keys, sort=False)[child].transform("nunique").to_numpy()
    return frac


def design(f):
    raw = f[["basal0", "basal1", "basal2"]].to_numpy(float)
    if not np.isfinite(raw).all():
        raise ValueError("Missing or nonfinite basal oxygen rate")
    mid = np.median(raw, axis=1)
    group, _ = pd.factorize(
        pd.MultiIndex.from_frame(f[["date", "plate", "donor", "culture"]]), sort=True
    )
    dg = f.assign(mid=mid).groupby("plate").mid.transform("median").to_numpy()
    out = pd.DataFrame(
        {
            "basal": mid,
            "well_mean": raw.mean(1),
            "end": raw[:, -1],
            "trend": raw[:, 2] - raw[:, 0],
            "curvature": raw[:, 2] - 2 * raw[:, 1] + raw[:, 0],
            "plate_center": dg,
        }
    )
    for j in range(3):
        out[f"basal{j}"] = raw[:, j]
    cols = [
        "center",
        "noise",
        "between",
        "reliability",
        "latent",
        "deviation",
        "count",
        "q10",
        "q90",
        "group_trend",
        "group_curvature",
    ]
    summary = np.zeros((len(f), len(cols)))
    for idx in f.groupby(
        ["date", "plate", "donor", "culture"], sort=True
    ).indices.values():
        native = raw[idx]
        m = mid[idx]
        center = np.median(m)
        # Common drift across instrument cycles is measured in simultaneous wells.
        drift = np.median(native - m[:, None], axis=0)
        error = native - m[:, None] - drift
        noise = float(np.median(np.sum(error**2, axis=1) / 2)) / 3
        between = float((1.4826 * np.median(abs(m - center))) ** 2)
        reliability = float(np.clip(1 - noise / max(between, 1e-10), 0, 1))
        deviation = reliability * (m - center)
        q10, q90 = np.quantile(m, [0.1, 0.9])
        summary[idx] = np.column_stack(
            np.broadcast_arrays(
                center,
                np.sqrt(noise),
                np.sqrt(between),
                reliability,
                center + deviation,
                deviation,
                len(idx),
                q10,
                q90,
                np.median(native[:, 2] - native[:, 0]),
                np.median(native[:, 2] - 2 * native[:, 1] + native[:, 0]),
            )
        )
    out = pd.concat([out, pd.DataFrame(summary, columns=cols)], axis=1)
    well = f.well.str.extract(r"^([A-Za-z]+)(\d+)$")
    if well.isna().any().any():
        raise ValueError("Unknown well coordinate")
    out["plate_row"] = [ord(n.upper()) - ord("A") for n in well[0]]
    out["plate_column"] = well[1].astype(int).to_numpy()
    out["edge"] = out.plate_row.isin([0, 7]) | out.plate_column.isin([1, 12])
    past = pd.to_datetime(f.date.astype(str), format="%Y%m%d")
    out["acquisition_days"] = (past - past.min()).dt.days.to_numpy(float)
    return out, group


def within_slope(deviation, y, groups, w):
    residual = (
        np.asarray(y) - pd.Series(y).groupby(groups).transform("median").to_numpy()
    )
    d = np.asarray(deviation)
    s = np.sum(w * d * d)
    return float(np.clip(np.sum(w * d * residual) / max(s, 1e-12), -1, 2.5))


def weighted_median(values, w):
    idx = np.argsort(values)
    return float(values[idx[np.searchsorted(np.cumsum(w[idx]), w.sum() / 2)]])


def pooled_offset(keys, calibration, residual, precision=3):
    errors = pd.DataFrame({"key": calibration, "value": residual})
    group = errors.groupby("key").value.agg(["median", "size"])
    adj = (group["median"] * group["size"] / (group["size"] + precision)).to_dict()
    return np.array([adj.get(k, 0.0) for k in keys])


def native_forecast(f, ex, groups, y, tr, query):
    if set(groups[tr]) & set(groups[query]):
        raise ValueError("A physical sample crossed the training split")
    X = ex.iloc[tr]
    Q = ex.iloc[query]
    if not np.isfinite(y[tr]).all():
        raise ValueError("Missing calibration response")
    w = well_weights(f.iloc[tr])
    group_tr = groups[tr]
    sample = f.iloc[tr][["donor", "condition", "date"]].copy()
    sample["context"] = [context_label(v) for v in sample.condition]
    sample["group"] = group_tr
    sample["y"] = y[tr]
    sample["x"] = X.center.to_numpy()
    centers = sample.groupby("group", sort=True).agg(
        {
            "x": "median",
            "y": "median",
            "date": "first",
            "donor": "first",
            "context": "first",
        }
    )
    common = np.abs(centers.x.to_numpy()) > 1e-8
    ratio = (
        float(np.median(centers.y.to_numpy()[common] / centers.x.to_numpy()[common]))
        if common.any()
        else 0.0
    )
    eligible = np.abs(X.basal.to_numpy()) > 1e-8
    individual_ratio = (
        weighted_median(y[tr][eligible] / X.basal.to_numpy()[eligible], w[eligible])
        if eligible.any()
        else 0.0
    )
    q = Q.center.to_numpy()
    residual = centers.y.to_numpy() - ratio * centers.x.to_numpy()
    donor = f.donor.iloc[query].to_numpy()
    ctx = np.array([context_label(d) for d in f.condition.iloc[query]])
    donor_off = pooled_offset(donor, centers.donor.to_numpy(), residual)
    ctx_off = pooled_offset(
        ctx, centers.context.to_numpy(), residual - donor_off_train(centers, residual)
    )
    pairs = np.array([str(d) + "/" + str(c) for d, c in zip(donor, ctx, strict=True)])
    oldpairs = (centers.donor + "/" + centers.context).to_numpy()
    fine = pooled_offset(pairs, oldpairs, residual, 1.0)
    group_resp = ratio * q + 0.5 * (donor_off + ctx_off + fine)
    slope = within_slope(X.deviation.to_numpy(), y[tr], group_tr, w)
    raw_slope = within_slope((X.basal - X.center).to_numpy(), y[tr], group_tr, w)
    delta = Q.deviation.to_numpy()
    base = Q.basal.to_numpy()
    out = {
        "no_change": base,
        "population": np.full(len(q), weighted_median(y[tr], w)),
        "fraction/individual": individual_ratio * base,
        "fraction/sample": ratio * q,
        "fraction/sample_scaled": ratio * base,
        "kinetic/group": group_resp,
        "kinetic/donor_condition": group_resp + slope * delta,
        "kinetic/no_shrinkage": group_resp + raw_slope * (base - q),
        "kinetic/no_identity": ratio * q + slope * delta,
        "kinetic/donor_only": ratio * q + donor_off + slope * delta,
        "kinetic/context_only": ratio * q + ctx_off + slope * delta,
        "kinetic/no_within_response": group_resp,
        "kinetic/raw_rate_fraction": ratio * Q.latent.to_numpy(),
    }
    for tag, est in (
        ("linear", LinearRegression()),
        ("huber", HuberRegressor(max_iter=800)),
    ):
        est.fit(X[["basal"]], y[tr], sample_weight=w * len(w))
        out["basal/" + tag] = est.predict(Q[["basal"]])
    for key in ("basal", "latent", "center"):
        v = X[key].to_numpy()
        targ = y[tr]
        valid = (v > 0) & (targ > 0)
        if valid.sum() < 3:
            out["basal/log_" + key] = individual_ratio * Q[key].to_numpy()
        else:
            reg = Ridge(1.0).fit(
                np.log(v[valid, None]),
                np.log(targ[valid]),
                sample_weight=w[valid] * len(w),
            )
            out["basal/log_" + key] = np.exp(
                np.clip(
                    reg.predict(np.log(np.maximum(Q[key].to_numpy(), 0.01))[:, None]),
                    -15,
                    15,
                )
            )
    return out, slope, raw_slope


def donor_off_train(centers, residual):
    return pooled_offset(centers.donor.to_numpy(), centers.donor.to_numpy(), residual)


def weights(panels):
    choices = (
        np.array([(i, j, 20 - i - j) for i in range(21) for j in range(21 - i)], float)
        / 20
    )
    risks = []
    for o, y, w, ref in panels:
        if (
            o.shape != (len(y), 3)
            or not np.isfinite(o).all()
            or ref <= 0
            or not np.isclose(sum(w), 1)
        ):
            raise ValueError("Incomplete cross-laboratory calibration folds")
        risks.append(w @ abs(o @ choices.T - y[:, None]) / ref)
    return choices[
        np.argmin(
            np.max(risks, axis=0) + 0.002 * np.sum((choices - 1 / 3) ** 2, axis=1)
        )
    ]


def prepare(root, site):
    src = root / site
    f = pd.read_csv(
        src / "early.csv",
        dtype={"date": str, "donor": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    cal = pd.read_csv(src / "calibration.csv", float_precision="round_trip")
    valid = f.set_index("well_id").role
    if (
        f.well_id.duplicated().any()
        or cal.well_id.duplicated().any()
        or not set(cal.well_id) <= set(valid[valid == "calibration"].index)
    ):
        raise ValueError("Original physical calibration role mismatch")
    y = cal.set_index("well_id").response.reindex(f.well_id).to_numpy(float)
    train = f.role.eq("calibration").to_numpy() & np.isfinite(y)
    test = f.role.eq("held").to_numpy()
    if np.isfinite(y[test]).any():
        raise ValueError("Held oxygen response present")
    x, unit = design(f)
    tab = f[["donor", "condition"]].copy()
    tab["context"] = [context_label(v) for v in f.condition]
    cov = pd.get_dummies(tab.astype(str), dtype=float)
    matrix = np.c_[x.to_numpy(float), cov.to_numpy()]
    local = root / "models"
    local.mkdir(exist_ok=True)
    np.savez_compressed(
        local / (site + "_features.npz"),
        ids=f.well_id.to_numpy(str),
        y=y,
        train=train,
        test=test,
        unit=unit,
        names=np.array(x.columns, str),
        early=x.to_numpy(float),
        full=matrix,
        no_identity=np.c_[
            x.to_numpy(float), pd.get_dummies(tab.context, dtype=float).to_numpy()
        ],
    )
    return f, x, unit, y, train, test


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=SITES)
    a = p.parse_args()
    prepare(a.root, a.site)
