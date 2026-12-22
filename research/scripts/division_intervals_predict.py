"""Forecast remaining time from an observed FUCCI trace ending at an 8, 12 or 16 h landmark."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from division_intervals import ARCHIVES, SPEEDS, adjust_bounds, donor_role, engines, extract, prefix, traces
from division_intervals_matched import METHODS, adapted, local_timing
from fucci_division_forecast import AGES, fingerprint, live_features
from lineage_clock import load


def apply_corrections(values, calibration):
    forecasts = {}
    for name, quantiles in values.items():
        for alpha, a, b in ((0.1, 0, 4), (0.2, 1, 3)):
            c = calibration[f"{name}/{alpha}"]
            for mode, width in (("pooled", c["pooled"]), ("worst_prefix", max(c["group"].values()))):
                key = f"{name}.{mode}.{int(100*(1-alpha))}"
                forecasts[key] = adjust_bounds(quantiles[:, a], quantiles[:, 2], quantiles[:, b], width)[
                    0
                ].tolist()
    return forecasts


def matched_histories(tracks, reference_prefix, budget, age):
    names = sorted(
        (n for n in tracks if prefix(n) == reference_prefix),
        key=lambda n: hashlib.sha256(n.encode()).digest(),
    )
    ids, x, y = extract({n: tracks[n] for n in names[:budget]}, age)
    if len(ids) < 3:
        raise ValueError("Need at least three different completed reference cells still at risk at this age")
    return ids, x, y


def forecast(track, age, donor, frozen, matched_reference=None, reference_prefix=None, budget=None):
    released = load(frozen)
    if fingerprint(donor) != released["file_sha256"][ARCHIVES["donor"]]:
        raise ValueError("Unexpected reference archive")
    history = live_features(track, age)
    fit = {n: t for n, t in traces(donor).items() if donor_role(n) == "fit"}
    libs = {s: extract(fit, age, s)[1:] for s in SPEEDS}
    if matched_reference is None:
        raw = engines(libs, history[None, :])
        return apply_corrections(raw, released["landmarks"][str(age)]["calibration_corrections"])
    _, cx, cy = matched_histories(traces(matched_reference), reference_prefix, budget, age)
    q = engines(libs, np.vstack([cx, history]))
    source = {m: q[m][:-1, 2] for m in METHODS}
    target = {m: q[m][-1:, 2] for m in METHODS}
    fitted = adapted(cy, source, target)
    fitted["matched_nearest_shrunk"] = local_timing(cx, cy, history[None, :])
    prediction = {k: v[0].tolist() for k, v in fitted.items()}
    return {"matched_reference_cells_at_risk": len(cy), "nominal_coverage": 0.9, "intervals": prediction}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("donor", type=Path)
    p.add_argument(
        "trace", type=Path, help="Two reporters in published order, 5-minute measurements since mitosis"
    )
    p.add_argument("--age", type=int, choices=AGES, required=True)
    p.add_argument(
        "--frozen",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "division_intervals_frozen.json.gz",
    )
    p.add_argument(
        "--matched-reference",
        type=Path,
        help="A separate acquisition of completed tracks under the same condition",
    )
    p.add_argument("--reference-prefix")
    p.add_argument("--reference-budget", type=int)
    a = p.parse_args()
    if bool(a.matched_reference) != bool(a.reference_prefix) or (
        a.reference_budget is not None and (a.reference_budget < 3 or not a.matched_reference)
    ):
        p.error("A matched reference requires a prefix and optional budget of at least three cells")
    print(
        json.dumps(
            {
                "age_h": a.age,
                "fields": ["lower_remaining_h", "median_remaining_h", "upper_remaining_h"],
                "estimates": forecast(
                    np.load(a.trace, allow_pickle=False),
                    a.age,
                    a.donor,
                    a.frozen,
                    a.matched_reference,
                    a.reference_prefix,
                    a.reference_budget,
                ),
            },
            indent=2,
            allow_nan=False,
        )
    )
