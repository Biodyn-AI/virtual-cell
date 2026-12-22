"""Estimate old-protein retention at a second time across physically calibrated pulse labels."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from repeat_turnover_timed import (
    features,
    fit_transport,
    physical_controls,
    summarize_genes,
)
from scipy.special import betaln

SITES = ("colorado", "padova", "colorado_diff")
ARCHIVE = {
    "dalian": ("2026-12-07-repeat-turnover", 6),
    "munich": ("2026-12-07-repeat-turnover", 6),
    "swiss": ("2026-12-07-repeat-turnover-external", 6),
    "dundee": ("2026-12-07-repeat-turnover-external", 6),
    "madrid": ("2026-12-07-repeat-turnover-6to7h", 6),
    "bcell": ("2026-12-07-repeat-turnover-6to7h", 7),
    "monocyte": ("2026-12-07-repeat-turnover-6to7h", 7),
}


def beta_projection(early, ratio, concentration):
    early = np.asarray(early, float)
    if ratio <= 0 or concentration <= 0 or ((early < 0) | (early > 1)).any():
        raise ValueError(
            "Invalid retention fraction, time ratio or kinetic concentration"
        )
    if np.isinf(concentration):
        return early**ratio
    v = early.copy()
    inside = (early > 0) & (early < 1)
    a = early[inside] * concentration
    b = (1 - early[inside]) * concentration
    v[inside] = np.exp(betaln(a + ratio, b) - betaln(a, b))
    return v


def fit_kinetic(early, y, fit, hours):
    fit = np.asarray(fit, bool) & np.isfinite(y)
    if fit.sum() < 3:
        raise ValueError("Too few separate calibration genes")
    picked = []
    for c in (np.inf, 256.0, 64.0, 16.0, 4.0, 1.0, 0.25):
        pred = beta_projection(early, 24 / hours, c)
        offset = float(np.median(y[fit] - pred[fit]))
        adjusted = np.clip(pred + offset, 0, 1)
        error = np.mean(abs(adjusted[fit] - y[fit]))
        picked.append((error, c, offset, adjusted))
    # Stable ties favor the single-rate law or the least change from it.
    err, c, off, pred = min(picked, key=lambda v: v[0])
    return pred, {
        "concentration": float(c) if np.isfinite(c) else None,
        "offset": off,
        "calibration_mae": float(err),
    }


def normalize_source(z):
    ids = np.char.upper(np.char.strip(np.asarray(z["ids"], str)))
    role = np.asarray(z["anchor"], bool)
    early = np.asarray(z["early"], float)
    late = np.asarray(z["late_cal"], float)
    physical = np.asarray(z["physical"], str)
    if (
        len(set(ids)) != len(ids)
        or (ids == "").any()
        or len(set(physical)) != len(physical)
    ):
        raise ValueError("Ambiguous native protein or physical sample identities")
    if (
        early.shape != (len(ids), len(physical))
        or late.shape != early.shape
        or role.shape != (len(ids),)
    ):
        raise ValueError("Different receiving protein and sample axes")
    if np.isfinite(late[~role]).any():
        raise ValueError("Receiving held values disclosed")
    if (
        not np.isfinite(early).any(1).all()
        or np.nanmin(early) < 0
        or np.nanmax(early) > 1
    ):
        raise ValueError("Invalid bounded physical early fraction")
    t = np.asarray(z["hours"], float)
    times = np.unique(t[np.isfinite(t)])
    if len(times) != 1 or times[0] not in (6.0, 7.5):
        raise ValueError("Unregistered early time")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "gene": ids,
            "anchor": role,
            "early": early,
            "time": float(times[0]),
            "late": np.nanmedian(late, axis=1),
            "physical": physical,
        }


def historical(root, sources=None):
    records = {}
    for s, (folder, hour) in (ARCHIVE if sources is None else sources).items():
        p = root.parent / folder
        with np.load(p / (s + "_local.npz")) as e, np.load(p / (s + "_truth.npz")) as t:
            r = summarize_genes(e, hour, t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r["late"] = np.nanmedian(r["late_physical"], axis=1)
        records[s] = r
    return records


def prepare(root, site, *, historical_sources=None):
    with np.load(root / (site + "_local.npz")) as z:
        group = normalize_source(z)
        more = {}
        # These are direct early measurements or their physical precision estimates.
        # Prior Colorado membership and source fitted rates are never model features.
        for key in ("peptides", "early_rsd", "old_unbounded"):
            if key in z:
                m = np.asarray(z[key], float)
                if m.ndim == 1:
                    m = m[:, None]
                if m.shape[0] != len(group["gene"]):
                    raise ValueError("Evidence axis differs at " + key)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    more[key] = np.c_[
                        np.nanmedian(m, 1), np.nanstd(m, 1), np.isfinite(m).sum(1)
                    ]
    e = group["early"]
    t = group["time"]
    y = group["late"]
    ids = group["gene"]
    q = np.nanmedian(e, axis=1)
    h = historical(root, historical_sources)
    x, p = features(group, h)
    native = {
        "time/single_median": q ** (24 / t),
        "time/median_single": np.nanmedian(e ** (24 / t), axis=1),
        "time/mean_single": np.nanmean(e ** (24 / t), axis=1),
        "early_median": q,
    }
    for concentration in (1.0, 4.0, 16.0, 64.0, 256.0):
        native["time/beta_" + str(concentration)] = beta_projection(
            q, 24 / t, concentration
        )
    fit = group["anchor"] & np.isfinite(y)
    all_rows = np.ones(len(q), bool)
    native.update(fit_transport(x, p, y, fit, all_rows))
    native.update(physical_controls(q, y, fit, all_rows, t))
    pred, info = fit_kinetic(q, y, fit, t)
    native["kinetic/calibrated_beta"] = pred
    chem = np.column_stack(list(more.values())) if more else np.empty((len(q), 0))
    spread = np.nanmedian(abs(e - q[:, None]), axis=1)
    generic = np.column_stack(
        [
            q,
            spread,
            np.isfinite(e).sum(1),
            q ** (24 / t),
            np.nanmean(e ** (24 / t), axis=1),
            *list(native.values())[:9],
        ]
    )
    # The numerical design contains no output of calibration-dependent fits. Refit
    # every such component in its own cross-validation fold before constructing residuals.
    evidence = np.c_[
        np.nan_to_num(chem, nan=-2.0, posinf=-2.0, neginf=-2.0), ~np.isfinite(chem)
    ]
    full = np.c_[x, generic, evidence]
    shape = np.c_[generic, evidence]
    p = root / "models"
    p.mkdir(exist_ok=True)
    names = list(native)
    np.savez_compressed(
        p / (site + "_features.npz"),
        ids=ids,
        train=fit,
        test=~group["anchor"],
        y=y,
        hour=t,
        q=q,
        full=full,
        no_evidence=np.c_[x, generic],
        no_history=shape,
        native=np.column_stack([native[k] for k in names]),
        names=np.array(names),
    )
    (p / (site + "_native_review.json")).write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=SITES)
    a = p.parse_args()
    prepare(a.root, a.site)
