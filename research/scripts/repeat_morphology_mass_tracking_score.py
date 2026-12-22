"""Evaluate original frozen forecasts on independent, position-linked optical detections."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_source import digest
from repeat_morphology_mass_extension import verify
from repeat_morphology_mass_gate import validate
from repeat_morphology_mass_score import paired_gain, tables


def cohorts(original, position, matched):
    pair = np.isfinite(original) & np.isfinite(position)
    if not np.all(np.isin(matched[pair], (0, 1))):
        raise ValueError("Both measured detections lack an identity comparison")
    return {
        "position_only": np.isfinite(position),
        "same_detection": pair & (matched == 1),
        "different_detection": pair & (matched == 0),
    }


def review(root, source, extension, primary_sha, extra_sha):
    first = root / "f32_joint_numeric_seal.json"
    original = validate(
        first, source / "registry.json", source / "issued.csv", primary_sha
    )
    extended = verify(
        extension / "f35_joint_numeric_seal.json",
        first,
        source / "issued.csv",
        extra_sha,
    )
    auth = json.loads((source / "geometry_release.json").read_text())
    plan = source / "geometry_plan_receipt.json"
    if auth["registration_sha256"] != digest(plan) or json.loads(plan.read_text())[
        "scorer_sha256"
    ] != digest(Path(__file__)):
        raise ValueError("Origin of the sensitivity comparison changed")
    if (
        auth["primary_seal_sha256"] != primary_sha
        or auth["secondary_seal_sha256"] != extra_sha
        or auth["outcome_sha256"] != digest(source / "geometry_held_outcomes.csv")
    ):
        raise ValueError("Invalid positional measurement release")
    source_auth = json.loads((source / "held_receipt.json").read_text())
    if source_auth["outcomes_sha256"] != digest(source / "held_outcomes.csv"):
        raise ValueError("Original measurement receipt differs")

    def frame(name):
        return pd.read_csv(source / name, float_precision="round_trip")

    roster = frame("issued.csv").query("role == 'test'").reset_index(drop=True)
    held = frame("held_outcomes.csv")
    geometry = frame("geometry_held_outcomes.csv")
    if not roster.track_id.equals(held.track_id) or not roster.track_id.equals(
        geometry.track_id
    ):
        raise ValueError("Tracking sensitivity lost or reordered original cells")
    y = held.mass8.to_numpy()
    alt = geometry.geometry_mass8.to_numpy()
    strata = cohorts(y, alt, geometry.same_detection.to_numpy())
    np.testing.assert_allclose(
        y[strata["same_detection"]], alt[strata["same_detection"]], rtol=0, atol=1e-8
    )
    prefix = roster.mass4.to_numpy()
    output = {}
    with (
        np.load(root / "forecasts.npz") as a,
        np.load(extension / "additional.npz") as e,
    ):
        if (
            a["ids"].tolist() != roster.track_id.tolist()
            or e["ids"].tolist() != roster.track_id.tolist()
        ):
            raise ValueError("Different numerical cohort")
        for family, choice, names, values in [
            (32, original["nominee"], a["names"].tolist(), a["values"]),
            (
                35,
                extended["nominee"],
                [*a["names"].tolist(), *["F35/" + n for n in e["names"]]],
                np.column_stack([a["values"], e["values"]]),
            ),
        ]:
            for site in ("York", "Utah"):
                site_mask = roster.site.to_numpy() == site
                for label, valid in strata.items():
                    idx = np.flatnonzero(site_mask & valid)
                    result = {"issued": int(site_mask.sum()), "scored": len(idx)}
                    if len(idx):
                        block = roster.iloc[idx]
                        truth = np.log2(alt[idx] / prefix[idx])
                        dates, loss = tables(
                            block, np.abs(values[idx] - truth[:, None])
                        )
                        result.update(
                            paired_gain(loss, names.index(choice), names, family)
                        )
                        result["dates"] = dates
                    output[f"{family}/{site}/{label}"] = result
    print(
        json.dumps(
            {
                "position_release_sha256": digest(source / "geometry_release.json"),
                "panels": output,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "extension"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("primary_sha")
    parser.add_argument("extra_sha")
    review(**vars(parser.parse_args()))
