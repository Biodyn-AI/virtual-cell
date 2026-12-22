"""Fit physiologically timed curves to independent physical donor calibration measurements."""

import argparse
import hashlib
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz
from sklearn.isotonic import IsotonicRegression


def weighted_median(values, weights):
    v, w = np.asarray(values), np.asarray(weights)
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cumulative = np.cumsum(w)
    half = cumulative[-1] / 2
    i = min(np.searchsorted(cumulative, half - 1e-12), len(v) - 1)
    if i + 1 < len(v) and abs(cumulative[i] - half) < 1e-12:
        return float((v[i] + v[i + 1]) / 2)
    return float(v[i])


def median(values, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def fit_curves(early, late, ratio):
    """Treat each gene as one unit, regardless of how many physical samples were observed."""
    observed = np.isfinite(early) & np.isfinite(late)
    n = int(observed.any(1).sum())
    x, y = early[observed], late[observed]
    if n < 8 or len(np.unique(x)) < 2:
        return None, n
    weights = np.broadcast_to(
        1 / np.maximum(observed.sum(1, keepdims=True), 1), early.shape
    )[observed].copy()
    offsets = {}
    for exponent in sorted(set(np.arange(0.25, 12.25, 0.25)) | {ratio}):
        power = x**exponent
        offset = weighted_median(y - power, weights)
        loss = np.average(np.abs(np.clip(power + offset, 0, 1) - y), weights=weights)
        offsets[exponent] = (loss, offset)
    exponent = min(offsets, key=lambda k: (offsets[k][0], abs(k - ratio), k))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        x, y, sample_weight=weights
    )
    return (
        weighted_median(y, weights),
        offsets[ratio][1],
        exponent,
        offsets[exponent][1],
        iso,
    ), n


def curves_at(model, x, ratio):
    if model is None:
        return {key: x**ratio for key in ("constant", "offset", "power", "isotonic")}
    center, shift, power, power_shift, iso = model
    return {
        "constant": np.full(len(x), center),
        "offset": np.clip(x**ratio + shift, 0, 1),
        "power": np.clip(x**power + power_shift, 0, 1),
        "isotonic": iso.predict(x),
    }


def fit_bank(early, late, fit, condition, ratio):
    pool, _ = fit_curves(early[fit], late[fit], ratio)
    groups = {}
    for state in np.unique(condition):
        match = condition == state
        model, _ = fit_curves(early[fit][:, match], late[fit][:, match], ratio)
        groups[state] = model if model is not None else pool
    baseline = median(early, 1)
    donor_count = []
    by_donor = []
    for j, state in enumerate(condition):
        x = early[:, j]
        repeated = fit & np.isfinite(x) & (np.isfinite(early).sum(1) >= 2)
        shift = (
            float(np.median(x[repeated] - baseline[repeated])) if repeated.any() else 0
        )
        # Fitted donor curves see only truly paired measurements. A missing early
        # value is filled only in the separately reported all-donor summary.
        complete = np.where(np.isfinite(x), x, np.clip(baseline + shift, 0, 1))
        local, n = fit_curves(early[fit, j : j + 1], late[fit, j : j + 1], ratio)
        donor_count.append(n)
        pooled = curves_at(pool, complete, ratio)
        group = curves_at(groups[state], complete, ratio)
        donor = curves_at(local, complete, ratio) if local is not None else group
        w = n / (n + 32) if local is not None else 0
        curves = {"physical_power": complete**ratio}
        for family in pooled:
            curves["pooled/" + family] = pooled[family]
            curves["group/" + family] = group[family]
            curves["donor/" + family] = donor[family]
            curves["shrunk_donor/" + family] = (
                w * donor[family] + (1 - w) * group[family]
            )
        by_donor.append(curves)
    out = {}
    for name in by_donor[0]:
        physical = np.column_stack([d[name] for d in by_donor])
        out[name] = median(np.where(np.isfinite(early), physical, np.nan), 1)
        out["all_donors/" + name] = np.median(physical, axis=1)
    return out, donor_count


COMPONENTS = ("shrunk_donor/isotonic", "shrunk_donor/power", "pooled/isotonic")


def issue(ids, early, late, anchor, condition, hours):
    if not (
        early.shape == late.shape == (len(ids), len(condition))
        and len(np.unique(ids)) == len(ids)
    ):
        raise ValueError("Invalid physical gene axes")
    if np.isfinite(late[~anchor]).any():
        raise ValueError("A held 24-hour measurement is visible")
    if not np.isfinite(early).any(1).all() or hours not in (6, 7.5):
        raise ValueError("Missing or unregistered early measurement")
    if any(
        (v[np.isfinite(v)] < 0).any() or (v[np.isfinite(v)] > 1).any()
        for v in (early, late)
    ):
        raise ValueError("Invalid physical old-protein fraction")
    fit = anchor & np.isfinite(late).any(1)
    ratio = 24 / hours
    bank, count = fit_bank(early, late, fit, condition, ratio)
    fold = np.array(
        [
            int.from_bytes(
                hashlib.sha256(("F27-physical/" + g).encode()).digest()[:8], "big"
            )
            % 3
            for g in ids
        ]
    )
    oof = np.full((len(ids), 3), np.nan)
    for k in range(3):
        test = fit & (fold == k)
        if test.any():
            cross, _ = fit_bank(early, late, fit & ~test, condition, ratio)
            oof[test] = np.column_stack([cross[n][test] for n in COMPONENTS])
    target = median(late[fit], 1)
    candidates = [np.array(t) / 4 for t in product(range(5), repeat=3) if sum(t) == 4]
    means = np.full(3, 1 / 3)
    weights = (
        min(
            candidates,
            key=lambda w: (
                np.mean(abs(oof[fit] @ w - target)),
                np.sum((w - means) ** 2),
                tuple(w),
            ),
        )
        if fit.any()
        else means
    )
    single = (
        np.argmin(np.mean(abs(oof[fit] - target[:, None]), axis=0)) if fit.any() else 0
    )
    inputs = np.column_stack([bank[n] for n in COMPONENTS])
    bank["cv/donor_stack"] = inputs @ weights
    bank["cv/best_donor_component"] = inputs[:, single]
    bank["cv/equal_donor_stack"] = inputs.mean(1)
    names = sorted(bank)
    return {
        "ids": ids[~anchor],
        "train_ids": ids[fit],
        "names": np.array(names),
        "values": np.column_stack([bank[n][~anchor] for n in names]),
        "component_names": np.array(COMPONENTS),
        "oof": oof[fit],
        "weights": weights,
        "per_donor_paired_calibrators": np.array(count),
    }


def run(root, site):
    source = root / f"{site}_local.npz"
    with np.load(source) as s:
        if len(set(s["hours"])) != 1:
            raise ValueError("Variable time within a registered study")
        output = issue(
            s["gene"],
            s["early"],
            s["late_cal"],
            s["anchor"],
            s["condition"],
            float(s["hours"][0]),
        )
        physical = s["physical"].tolist()
    if not np.isfinite(output["values"]).all():
        raise ValueError("Incomplete donor-specific forecasts")
    p = root / "models" / f"{site}_donor_controls.npz"
    save_npz(p, output)
    save_json(
        p.with_suffix(".json"),
        {
            "method_count": len(output["names"]),
            "n_calibration": len(output["train_ids"]),
            "n_held": len(output["ids"]),
            "physical_paired_calibration_genes": dict(
                zip(physical, output["per_donor_paired_calibrators"].tolist())
            ),
            "weights": output["weights"].tolist(),
            "plan_sha256": digest(root / "donor_controls_plan.md"),
            "code_sha256": digest(Path(__file__)),
            "local_data_sha256": digest(source),
            "forecast_sha256": digest(p),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=["colorado", "colorado_diff", "padova"])
    a = cli.parse_args()
    run(a.root, a.site)
