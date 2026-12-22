"""Summarize calibration-only tracking signatures and freeze early covariate thresholds."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd


def summarize(folder, source):
    published = pd.read_csv(source / "calibration_outcomes.csv").set_index("track_id")
    prefix = pd.read_csv(source / "issued.csv", float_precision="round_trip")
    prefix = prefix[prefix.role == "calibration"].set_index("track_id")
    raw = {}
    jobs = (folder / "calibration/jobs.txt").read_text().splitlines()
    for job in jobs:
        path = folder / "calibration" / (job + ".json.gz")
        part = json.load(gzip.open(path, "rt"))
        if set(raw) & set(part):
            raise ValueError("Repeated original cell in calibration")
        raw.update(part)
    observed = pd.DataFrame.from_dict(raw, orient="index").reindex(prefix.index)
    if len(raw) != len(published) or not np.array_equal(
        observed.official_finite, published.mass8.notna().loc[prefix.index]
    ):
        raise ValueError("Independent same-ID calibration endpoint differs")
    if not np.array_equal(
        observed.field_frame, published.field_imaged.loc[prefix.index]
    ):
        raise ValueError("Original field timing differs")
    mass = prefix[[f"mass{i}" for i in range(5)]].to_numpy()
    area = prefix[[f"area{i}" for i in range(5)]].to_numpy()
    xy = np.stack(
        [prefix[[f"{ax}{i}" for i in range(5)]].to_numpy() for ax in "xy"], axis=-1
    )
    hours = prefix.time4.to_numpy() - prefix.time0.to_numpy()
    features = {
        "decision_clock_h": prefix.decision_hours,
        "path_speed_um_h": np.linalg.norm(np.diff(xy, axis=1), axis=2).sum(1) / hours,
        "last_area_um2": area[:, -1],
        "area_change_log2": np.log2(area[:, -1] / area[:, 0]),
        "max_abs_mass_change_log2": abs(np.diff(np.log2(mass), axis=1)).max(1),
        "last_density_pg_um2": mass[:, -1] / area[:, -1],
    }

    def counts(p):
        present = p.official_finite.astype(bool)
        continuing = p.field_frame.astype(bool)
        missing = ~present & continuing
        return {
            "cases": len(p),
            "recorded_field": int(continuing.sum()),
            "same_id": int(present.sum()),
            "absent_during_imaging": int(missing.sum()),
            "position_only_recoveries": int((missing & (p.position_finite == 1)).sum()),
            "two_new_neighbors": int(
                (missing & (p.next_frame_new_ids_within_40px == 2)).sum()
            ),
            "mass_consistent_new_pair": int(
                (missing & (p.pair_mass_sum_plausible == 1)).sum()
            ),
            "both_same_software_lineage": int(
                (missing & (p.pair_same_source_lineage == 1)).sum()
            )
            if p.pair_same_source_lineage.notna().any()
            else None,
            "other_original_id_with_shared_lineage": int(
                (missing & (p.different_id_same_lineage_at_horizon == 1)).sum()
            )
            if p.different_id_same_lineage_at_horizon.notna().any()
            else None,
        }

    out = {}
    for site, ix in prefix.groupby("site").indices.items():
        panel = observed.iloc[ix]
        summary = {
            "total": counts(panel),
            "dates": {
                str(k): counts(panel.iloc[j])
                for k, j in prefix.iloc[ix].groupby("date").indices.items()
            },
        }
        for name, val in features.items():
            v = np.asarray(val)[ix]
            median = np.median(v)
            summary[name] = {
                "median": float(median),
                "lower": counts(panel.iloc[v < median]),
                "upper": counts(panel.iloc[v >= median]),
            }
        out[site] = summary
    (folder / "calibration_diagnostics.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("source", type=Path)
    print({k: d["total"] for k, d in summarize(**vars(cli.parse_args())).items()})
