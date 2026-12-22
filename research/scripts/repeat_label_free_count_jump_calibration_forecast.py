"""Diagnose four pre-existing calibration dates without examining either receiving test panel."""

import argparse
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_issue import direct_fields, read_inputs


def evaluate(stage, site):
    labeled = [r for r in read_inputs(stage, site) if r["role"] == "calibration"]
    observed = np.asarray([r["count"] for r in labeled])
    dates = np.array([r["group"] for r in labeled])
    values = {}
    for d in np.unique(dates):
        train = [r for r in labeled if r["group"] != d]
        test = [
            {k: v for k, v in r.items() if k != "count"}
            for r in labeled
            if r["group"] == d
        ]
        predictions = direct_fields(train, test)
        predictions["constant/reference_median"] = np.full(
            len(test), np.median([r["count"] for r in train])
        )
        for key, p in predictions.items():
            values.setdefault(key, np.full(len(labeled), np.nan))[dates == d] = p
    err = {}
    for key, pred in values.items():
        if not np.isfinite(pred).all():
            raise ValueError("Missing out-of-date prediction")
        log_error = np.abs(np.log2(1 + pred) - np.log2(1 + observed))
        err[key] = {
            "log_count_mae": float(log_error.mean()),
            "count_mae": float(np.abs(pred - observed).mean()),
            "per_date": {
                str(d): float(log_error[dates == d].mean()) for d in np.unique(dates)
            },
        }
    return {
        "site": site,
        "scope": "calibration-only diagnostics on four dates, six fields per date; excluded from historical nomination",
        "n": len(labeled),
        "methods": len(err),
        "source_roster_sha256": digest(stage / "source_roster.json"),
        "registered_optical_sha256": digest(stage / "optical_protocol.json"),
        "scores": err,
        "ids": [r["field"] for r in labeled],
        "observed": observed.tolist(),
        "forecasts": {k: p.tolist() for k, p in values.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("site", type=int, choices=[5, 10])
    a = p.parse_args()
    protected_json(
        a.jump / f"calibration_forecast_{a.site}.json", evaluate(a.jump, a.site)
    )
