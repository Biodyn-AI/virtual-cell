"""Held replication-pulse and cyclin-A challenges for competing division/exit clocks."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit, logit, ndtr

HASH = {
    11: "d646ec92fb4a8745dfe77639640e32cdc57d238988421f21272b6017f8ff97ee",
    12: "2c4ecad3f1bb7ba0fb14edab3b0e5b90d8d47a3a1192786edbe7410c28153564",
    19: "3edbb94c3d52db34a287bf3deb18052d72c6263edf05ec08803d15824da6cec0",
    22: "dc59d06c3ea54524696c4d36d5a89c5565e1c0e156d29f337ed708ba67bba632",
}
CHEM = ("HU", "thymidine")
HOURS = (0, 2, 4, 6)
QUANT = (0.25, 0.5, 0.75)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, v):
    p.write_bytes(
        gzip.compress(json.dumps(v, sort_keys=True, allow_nan=False).encode(), mtime=0)
    )


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def workbook(raw, number):
    path = raw / f"41586_2023_6274_MOESM{number}_ESM.xlsx"
    if digest(path) != HASH[number]:
        raise ValueError("Source workbook changed")
    return load_workbook(path, read_only=True, data_only=True)


def grid(centers, weight):
    centers = np.array(centers, float)
    p = np.array(weight, float)
    if (
        len(centers) < 2
        or not np.allclose(np.diff(centers), 1.0)
        or (p < 0).any()
        or not 99 < sum(p) < 101
    ):
        raise ValueError("Malformed timed frequency histogram")
    # Spread each published 1-h bin uniformly, truncating its support at zero.
    left = np.maximum(0, centers - 0.5)
    hi = centers + 0.5
    quant = (np.arange(40) + 0.5) / 40
    return (left[:, None] + (hi - left)[:, None] * quant).ravel(), np.repeat(
        p / p.sum() / 40, 40
    )


def race(m, p, e, q, elapsed=0.0):
    include = m > elapsed
    if not np.any(include):
        raise ValueError("Mitosis risk set has no support")
    # Tie midranks avoid a numerical tie advantage between binned distributions.
    cdf = np.r_[0, q.cumsum()]
    times = m[include] - elapsed
    before = cdf[np.searchsorted(e, times, "left")]
    after = cdf[np.searchsorted(e, times, "right")]
    return float(np.average((before + after) / 2, weights=p[include]))


def weighted_q(t, p, q):
    return float(t[np.searchsorted(p.cumsum(), q * p.sum())])


def timing_shift(half, control, treated):
    return float(half * np.log2(treated / control))


def quantiles(book, cols):
    answer = {}
    for k, c in zip(("mitosis", "exit"), cols):
        pairs = [
            (t, y / 100)
            for t, y in book["ED Fig. 9h"].iter_rows(
                min_row=6, min_col=c, max_col=c + 1, values_only=True
            )
            if isinstance(t, (float, int)) and isinstance(y, (float, int))
        ]
        x, y = np.asarray(pairs).T
        if (
            min(y) != 0
            or max(y) != 1
            or (np.diff(x) < 0).any()
            or (np.diff(y) < 0).any()
        ):
            raise ValueError("Unexpected cumulative distribution")
        answer[k] = np.interp(QUANT, y, x).tolist()
    return answer


def molecular(raw):
    a = workbook(raw, 12)
    b = workbook(raw, 22)
    try:
        row = next(a["Fig. 3l"].iter_rows(min_row=6, max_row=6, values_only=True))
        if row[2] != "U2OS":
            raise ValueError("Expected U2OS reporter line")
        half = float(row[3])
        concentrations = []
        for col in (3, 4):
            x = [
                v[0]
                for v in b["ED Fig. 9d"].iter_rows(
                    min_row=8, min_col=col, max_col=col, values_only=True
                )
                if isinstance(v[0], (float, int))
            ]
            concentrations.append(float(np.median(x)))
        ratio = concentrations[1] / concentrations[0]
        shift = timing_shift(half, *concentrations)
        ctrl = quantiles(b, (4, 13))
        methods = {}
        for name in ("unchanged", "exit_only", "shift_both", "proportional_exit"):
            methods[name] = {}
            for clock, times in ctrl.items():
                y = np.array(times)
                if name == "shift_both" or (name == "exit_only" and clock == "exit"):
                    y = y + shift
                if name == "proportional_exit" and clock == "exit":
                    y = y * ratio
                methods[name][clock] = np.maximum(0, y).tolist()
        return {
            "half_life": half,
            "medians_RFU": concentrations,
            "ratio": ratio,
            "shift_hours": shift,
            "control_quantiles": ctrl,
            "methods": methods,
        }
    finally:
        a.close()
        b.close()


def independent(raw):
    b = workbook(raw, 11)
    a = workbook(raw, 19)
    try:
        panel = list(b["Fig. 2e"].values)
        centers, p = zip(
            *[
                (t, v)
                for t, v in zip(panel[6][4:], panel[8][4:])
                if isinstance(t, (float, int))
            ]
        )
        e, q = grid(centers, p)
        mean_e = np.average(e, weights=q)
        sd_e = np.sqrt(np.average((e - mean_e) ** 2, weights=q))
        median_e = weighted_q(e, q, 0.5)
        frozen = {}
        features = {}
        for chem, sheet, first in zip(CHEM, ("ED Fig. 6e", "ED Fig. 6f"), (2, 6)):
            rows = list(a[sheet].values)
            pre = []
            pred = {}
            typical = {}
            for duration in HOURS:
                j = first + 3 * (duration // 2)
                pairs = [
                    (r[j], r[j + 1])
                    for r in rows[6:]
                    if isinstance(r[j], (int, float))
                    and isinstance(r[j + 1], (int, float))
                ]
                m, w = grid(*zip(*pairs))
                mu = float(np.average(m, weights=w))
                var = np.average((m - mu) ** 2, weights=w)
                median = weighted_q(m, w, 0.5)
                if not pre:
                    pre = [m, w]
                typical[duration] = mu
                pred[duration] = {
                    "race": race(m, w, e, q),
                    "single_exit_threshold": float(w[m > median_e].sum()),
                    "typical_mitosis": float(q[e < median].sum()),
                    "normal_race": float(ndtr((mu - mean_e) / np.sqrt(var + sd_e**2))),
                    "nominal_shift_race": race(pre[0] + duration, pre[1], e, q),
                    "no_delay": race(*pre, e, q),
                }
                for elapsed in (1, 2, 4):
                    pred[duration][f"race_elapsed{elapsed}"] = race(m, w, e, q, elapsed)
            frozen[chem] = pred
            features[chem] = typical
        return {
            "methods": frozen,
            "mean_mitosis_clock": features,
            "source_hashes": HASH,
            "U2OS": molecular(raw),
        }
    finally:
        b.close()
        a.close()


def replicate_fraction(chem, values):
    # ED6i stores fractions despite its percentage header. ED6h stores actual
    # percentages. Apply the known sheet encoding before any forecast fit.
    return np.asarray(values, dtype=float) / (100 if chem == "HU" else 1)


def trace_check(raw):
    by_agent = {}
    for chem, number, prefix in (
        ("HU", 11, "Fig. 2j"),
        ("thymidine", 19, "ED Fig. 6g"),
    ):
        book = workbook(raw, number)
        try:
            arm = {}
            for h in HOURS:
                sheet = book[f"{prefix} ({h}hrs)"]
                labels = [
                    r[165]
                    for r in sheet.values
                    if isinstance(r[2], int) and r[165] in (0, 1)
                ]
                arm[str(h)] = {
                    "traces": len(labels),
                    "exits": int(sum(labels)),
                    "fraction": float(np.mean(labels)),
                }
            by_agent[chem] = arm
        finally:
            book.close()
    return by_agent


def observations(raw, early=False):
    book = workbook(raw, 19)
    out = {}
    try:
        for chem, sheet, c in zip(CHEM, ("ED Fig. 6h", "ED Fig. 6i"), (7, 6)):
            rows = book[sheet].iter_rows(
                min_row=7, max_row=8 if early else 10, values_only=True
            )
            out[chem] = {}
            for r in rows:
                duration = int(r[c - 4])
                v = replicate_fraction(chem, r[c : c + 3])
                if not np.isfinite(v).all() or ((v < 0) | (v > 1)).any():
                    raise ValueError("Invalid replicate exit fractions")
                out[chem][str(duration)] = v.tolist()
            if set(out[chem]) != set(map(str, (0, 2) if early else HOURS)):
                raise ValueError("Unexpected pulse durations")
        return out
    finally:
        book.close()


def safe_logit(x):
    return logit(np.clip(x, 0.001, 0.999))


def early_freeze(raw, prior):
    observations0 = observations(raw, True)
    methods = {}
    for chem in CHEM:
        obs = observations0[chem]
        mu = prior["mean_mitosis_clock"][chem]
        y0, y2 = [float(np.mean(obs[h])) for h in ("0", "2")]
        l0, l2 = safe_logit(np.array([y0, y2]))
        frozen = prior["methods"][chem]
        offset = np.mean(
            [l0 - safe_logit(frozen["0"]["race"]), l2 - safe_logit(frozen["2"]["race"])]
        )
        out = {}
        for duration in HOURS:
            h = str(duration)
            out[h] = {
                "early_zero": y0,
                "early_last": y2,
                "early_dose_logit": float(expit(l0 + (l2 - l0) * duration / 2)),
                "early_duration_logit": float(
                    expit(l0 + (l2 - l0) * (mu[h] - mu["0"]) / (mu["2"] - mu["0"]))
                ),
                "early_race_offset": float(
                    expit(offset + safe_logit(frozen[h]["race"]))
                ),
            }
        methods[chem] = out
    return {"methods": methods, "early_replicates": observations0}


def evaluate(obs, methods, held):
    errors = {}
    brier = {}
    for chem, duration in held:
        p = np.asarray(obs[chem][duration])
        avg = p.mean()
        for key, q in methods[chem][duration].items():
            errors.setdefault(key, []).append(abs(q - avg))
            brier.setdefault(key, []).append(
                float(np.mean(p * (1 - q) ** 2 + (1 - p) * q**2))
            )
    return {
        k: {
            "mae_pp": float(100 * np.mean(v)),
            "expected_brier": float(np.mean(brier[k])),
        }
        for k, v in errors.items()
    }


def score(raw, base, cal):
    obs = observations(raw)
    methods = {
        a: {
            h: {**base["methods"][a][h], **cal["methods"][a][h]}
            for h in ("0", "2", "4", "6")
        }
        for a in CHEM
    }
    # Each cross-chemical forecast uses the completed other treatment only.
    for chem in CHEM:
        other = next(a for a in CHEM if a != chem)
        t = list(map(str, HOURS))
        y = np.array([np.mean(obs[other][h]) for h in t])
        mu = np.array([base["mean_mitosis_clock"][other][h] for h in t])
        slope, intercept = np.polyfit(mu, safe_logit(y), 1)
        offset = np.mean(
            safe_logit(y) - [safe_logit(base["methods"][other][h]["race"]) for h in t]
        )
        for h in t:
            methods[chem][h].update(
                other_pulse=float(np.mean(obs[other][h])),
                other_duration_logit=float(
                    expit(intercept + slope * base["mean_mitosis_clock"][chem][h])
                ),
                other_race_offset=float(
                    expit(offset + safe_logit(base["methods"][chem][h]["race"]))
                ),
            )
    b = workbook(raw, 22)
    try:
        actual = quantiles(b, (7, 16))
    finally:
        b.close()
    drug = {}
    for key, curves in base["U2OS"]["methods"].items():
        per = {
            k: float(np.mean(np.abs(np.array(v) - actual[k])))
            for k, v in curves.items()
        }
        drug[key] = {**per, "two_clock_mean_hours": float(np.mean(list(per.values())))}
    held = [(a, str(h)) for a in CHEM for h in (4, 6)]
    return {
        "replicate_exit": obs,
        "representative_trace_fates": trace_check(raw),
        "methods": methods,
        "late_held": evaluate(obs, methods, held),
        "all_doses": evaluate(obs, methods, [(a, str(h)) for a in CHEM for h in HOURS]),
        "U2OS": {"observed_siRNA_quantiles": actual, "quantile_MAE_hours": drug},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="stage", required=True)
    for name, inputs in (
        ("freeze", ()),
        ("calibrate", ("base",)),
        ("score", ("base", "cal")),
    ):
        q = s.add_parser(name)
        q.add_argument("raw", type=Path)
        for k in (*inputs, "out"):
            q.add_argument(k, type=Path)
        if name == "score":
            q.add_argument("--hashes", nargs=2, required=True)
    a = p.parse_args()
    if a.stage == "freeze":
        v = independent(a.raw)
    elif a.stage == "calibrate":
        v = early_freeze(a.raw, load(a.base))
        v["base_sha256"] = digest(a.base)
    else:
        if [digest(a.base), digest(a.cal)] != a.hashes or load(a.cal)[
            "base_sha256"
        ] != a.hashes[0]:
            raise ValueError("Changed locked forecasts")
        v = score(a.raw, load(a.base), load(a.cal))
        v["forecast_sha256"] = a.hashes
    save(a.out, v)
