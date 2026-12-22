"""Estimate latent final morphology and exposure-dependent mass drift on calibration dates."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from repeat_morphology_mass_fit import read_projection
from repeat_morphology_mass_models import (
    balanced,
    reference_rows,
    reference_state,
    weighted_median,
)
from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

MIDPOINTS = (0.03, 0.3, 3.0)
PENALTIES = (0.02, 0.2)


def latent(t, v):
    slopes = np.column_stack(
        [
            (v[:, j] - v[:, i]) / (t[:, j] - t[:, i])
            for i, j in combinations(range(5), 2)
        ]
    )
    rates = np.median(slopes, axis=1)
    estimate = np.median(v + rates[:, None] * (t[:, -1:] - t), axis=1)
    return rates, estimate - v[:, -1]


def columns(frame, design, ref, w, mid, mode="full"):
    t = design["times"]
    a = design["log_area"]
    m = design["log_mass"]
    columns = [np.ones(len(t))]
    lower = [-2]
    upper = [2]

    def add(x, low, high):
        columns.append(x)
        lower.append(low)
        upper.append(high)

    for v in (m,) if mode == "mass_only" else (a, m - a):
        rate, correction = latent(t, v)
        add(rate, 0, 6)
        add(reference_state(v, design, ref, w) - v[:, -1], 0, 1)
        if mode != "no_denoising":
            add(correction, 0, 1)
    if mode not in ("mass_only", "no_migration"):
        add(design["mobility"], -1, 1)
    doy = np.asarray(frame.drug == "doxorubicin", float)
    add(np.asarray(frame.site == "York", float), -1, 1)
    add(doy, -1, 1)
    if mode != "no_exposure":
        dose = frame.dose_uM.to_numpy()
        occ = dose / (mid + dose)
        clock = 1 - np.exp(-np.maximum(frame.decision_hours.to_numpy(), 0) / 24)
        add(clock, -1, 1)
        for group in (1 - doy, doy):
            add(group * occ, -1, 1)
            add(group * occ * clock, -1, 1)
    return np.column_stack(columns), np.array(lower), np.array(upper)


def robust_fit(x, lo, hi, y, ref, qu, w, penalty):
    reg = np.eye(x.shape[1]) * np.sqrt(penalty)
    reg[0, 0] = 0
    rw = np.ones(len(ref))
    for _ in range(8):
        scale = np.sqrt(w * rw)
        coef = lsq_linear(
            np.vstack([scale[:, None] * x[ref], reg]),
            np.r_[scale * y[ref], np.zeros(x.shape[1])],
            bounds=(lo, hi),
            method="bvls",
        ).x
        rw = 0.25 / np.maximum(np.abs(y[ref] - x[ref] @ coef), 0.25)
    return np.clip(x[qu] @ coef, -6, 6)


def name(mid, penalty):
    return f"area_density/drug_mid_{mid}/penalty_{penalty}"


def forecast(frame, d, y, tr, qu, full):
    ref = reference_rows(frame, tr)
    w = balanced(frame.iloc[ref])
    out = {}
    mass_rate, correction = latent(d["times"], d["log_mass"])
    out["naive/correction"] = correction[qu]
    out["naive/correction_median"] = correction[qu] + weighted_median(
        y[ref] - correction[ref], w
    )
    out["naive/correction_mass_slope"] = correction[qu] + mass_rate[qu] * (
        8 - d["times"][qu, -1]
    )
    for mid in MIDPOINTS:
        x, lo, hi = columns(frame, d, ref, w, mid)
        for penalty in PENALTIES:
            key = name(mid, penalty)
            out[key] = robust_fit(x, lo, hi, y, ref, qu, w, penalty)
            if full:
                for mode in (
                    "mass_only",
                    "no_denoising",
                    "no_exposure",
                    "no_migration",
                ):
                    v, l, h = columns(frame, d, ref, w, mid, mode)
                    out[key + "/" + mode] = robust_fit(v, l, h, y, ref, qu, w, penalty)
        if full:
            # Give flexible rivals the same raw coordinates, dose/clock, robust-state
            # features and physical references as the candidate at this midpoint.
            raw = np.column_stack([d["full"], x[:, 1:]])
            sc = StandardScaler().fit(raw[ref], sample_weight=w)
            v, q = sc.transform(raw[ref]), sc.transform(raw[qu])
            for style in ("direct", "residual"):
                baseline = correction[ref] if style == "residual" else 0
                anchor = correction[qu] if style == "residual" else 0
                rivals = {f"ridge_{p}": Ridge(p) for p in (1.0, 16.0, 100.0)}
                rivals["hist"] = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=130,
                    min_samples_leaf=18,
                    random_state=426,
                )
                for tag, model in rivals.items():
                    model.fit(v, y[ref] - baseline, sample_weight=w * len(w))
                    out[f"empirical/{mid}/{style}/{tag}"] = model.predict(q) + anchor
    return {k: np.clip(v, -6, 6) for k, v in out.items()}


def run(base, out):
    frame, d, y, tr, qu = read_projection(base)
    bank = forecast(frame, d, y, tr, qu, True)
    train_oof = {}
    for day in sorted(set(frame.date.iloc[tr])):
        fold = frame.date.iloc[tr].to_numpy() == day
        for n, v in forecast(frame, d, y, tr[~fold], tr[fold], False).items():
            train_oof.setdefault(n, np.full(len(tr), np.nan))[fold] = v
    w = balanced(frame.iloc[tr])
    candidates = [name(m, p) for m in MIDPOINTS for p in PENALTIES]
    errors = np.array(
        [np.average(abs(y[tr] - train_oof[n]), weights=w) for n in candidates]
    )
    names = sorted(bank)
    values = np.column_stack([bank[n] for n in names])
    if not np.isfinite(values).all() or not np.isfinite(errors).all():
        raise ValueError("Incomplete blind forecast")
    with out.open("wb") as stream:
        np.savez_compressed(
            stream,
            ids=frame.track_id.to_numpy(str)[qu],
            names=names,
            values=values,
            candidates=candidates,
            errors=errors,
            nominee=candidates[np.argmin(errors)],
            train_ids=frame.track_id.to_numpy(str)[tr],
            oof=np.column_stack([train_oof[n] for n in candidates]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.base, a.output)
