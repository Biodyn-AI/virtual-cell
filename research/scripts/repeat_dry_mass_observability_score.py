"""Measure four-hour observability on every issued track after the family-specific source release."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_gate import require_chronological_receipt
from repeat_dry_mass_observability import METHODS, digest, scored


def present(values):
    return np.isfinite(values) & (values > 0)


def calibration_bins(values, breaks):
    return np.searchsorted(breaks, values, side="right")


def clustered_brier(acq, y, prob):
    # Repeated cells share one physical culture. Compare on equal acquisition
    # dates and reselect the best alternative inside each of 4,096 date draws.
    unit = np.stack(
        [
            ((prob[acq == day] - y[acq == day, None]) ** 2).mean(axis=0)
            for day in sorted(set(acq))
        ]
    )
    rng = np.random.default_rng(86425)
    samples = rng.integers(len(unit), size=(4096, len(unit)))
    draws = unit[samples].mean(axis=1)
    margin = draws[:, :-1].min(axis=1) - draws[:, -1]
    obs = unit.mean(axis=0)
    return {
        "acquisitions": len(unit),
        "brier": dict(zip(METHODS, obs.tolist(), strict=True)),
        "strongest_other": METHODS[int(np.argmin(obs[:-1]))],
        "margin": float(obs[:-1].min() - obs[-1]),
        "interval95": np.quantile(margin, [0.025, 0.975]).tolist(),
    }


def site_score(root, source, model, lab, family, source_proof):
    arm = "untreated" if family == 25 else "treated"
    if lab == "York":
        lab_source = source / "York"
        truth_file = lab_source / f"{arm}_held_outcomes.csv"
        proof_file = lab_source / f"{arm}_release.json"
        censor = lab_source / f"{arm}_censoring.csv"
    elif lab == "Brno":
        truth_file = model / "brno/tables/held.csv"
        proof_file = model / "brno/tables/held.json"
        censor = None
    else:
        truth_file = source / "Utah/held_outcomes.csv"
        proof_file = source / "Utah/physical_release.json"
        censor = source / "Utah/censoring.csv"
    proof = json.loads(proof_file.read_text())
    original_hash = proof.get("joint_seal_sha256", proof.get("joint_forecast_sha256"))
    if original_hash != source_proof:
        raise ValueError(f"{lab} source release belongs to another forecast")
    original_truth = digest(truth_file)
    if original_truth != proof.get("future_sha256", proof.get("sha256")):
        raise ValueError(f"{lab} changed original source outcome")
    roster = pd.read_csv(root / f"{lab}_roster.csv.gz")
    with np.load(root / f"{lab}_forecast.npz") as bank:
        prob = bank["probabilities"]
    if lab == "York":
        use = roster.arm.eq(arm).to_numpy()
        roster = roster[use].reset_index(drop=True)
        prob = prob[use]
    truth = pd.read_csv(truth_file).set_index("track_id")
    if not truth.index.is_unique or not set(roster.track_id) <= set(truth.index):
        raise ValueError(f"{lab} source does not cover the initial cohort")
    if lab != "Brno" and len(truth) != len(roster):
        raise ValueError(f"Undeclared {lab} outcomes outside the enrolled roster")
    truth = truth.loc[roster.track_id]
    y = present(truth.mass_at_4h.to_numpy())
    out = {
        "physical_truth_sha256": original_truth,
        "observed_source": {n: scored(y, prob[:, i]) for i, n in enumerate(METHODS)},
    }
    out["date_balanced"] = clustered_brier(roster.acquisition.to_numpy(), y, prob)
    cuts = json.loads((root / "input_receipt.json").read_text())[lab]
    groups = {
        f"acquisition/{day}": roster.acquisition.eq(day).to_numpy()
        for day in sorted(roster.acquisition.unique())
    }
    for feature, key in [
        ("decision_hours", "clock_breaks"),
        ("last_mass_pg", "mass_breaks"),
    ]:
        bins = calibration_bins(roster[feature].to_numpy(), cuts[key])
        groups.update(
            {f"{feature}/calibration_bin_{b + 1}": bins == b for b in np.unique(bins)}
        )
    if censor is not None:
        timing = pd.read_csv(censor).set_index("track_id").loc[roster.track_id]
        for c in ("field_recorded_at_target", "target_after_last_field_frame"):
            groups[c] = timing[c].eq(1).to_numpy()
    out["strata"] = {k: scored(y[v], prob[v, -1]) for k, v in groups.items() if v.any()}
    if lab == "Utah":
        geometric = present(truth.centroid_mass_at_4h.to_numpy())
        same = truth.same_native_detection.eq(1).to_numpy()
        out["centroid_observability"] = {
            n: scored(geometric, prob[:, i]) for i, n in enumerate(METHODS)
        }
        out["linked_identifications"] = {
            "author_only": int((y & ~geometric).sum()),
            "centroid_only": int((geometric & ~y).sum()),
            "both_positive": int((geometric & y).sum()),
            "both_positive_same_detection": int((geometric & y & same).sum()),
        }
    return out


def evaluate(root, source, model, family):
    other, arm = ("Utah", "untreated") if family == 25 else ("Brno", "treated")
    primary = model / "joint_seal.json"
    require_chronological_receipt(primary, arm, other)
    joint = digest(primary)
    seal = root / "observability_seal.json"
    frozen = json.loads(seal.read_text())
    if frozen["methods"] != METHODS or any(
        digest(root / name) != v for name, v in frozen["files"].items()
    ):
        raise ValueError(
            "An observability forecast, source roster or numeric input changed"
        )
    return {
        "family": family,
        "primary_seal_sha256": joint,
        "observability_seal_sha256": digest(seal),
        "sites": {
            lab: site_score(root, source, model, lab, family, joint)
            for lab in ("York", other)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observability", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("family", type=int, choices=(25, 26))
    a = p.parse_args()
    print(
        json.dumps(
            evaluate(a.observability, a.source, a.model, a.family),
            indent=2,
            allow_nan=False,
        )
    )
