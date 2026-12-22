"""Reissue actual cell features after removing every peer recorded after the decision."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dry_mass_chronological import strict_features
from repeat_dry_mass_score import digest, immutable


def review(root):
    rows = pd.read_csv(
        root / "model_rows.csv.gz", keep_default_na=False, float_precision="round_trip"
    )
    for c in ("first_hours", "final_early_hours", "final_early_frame"):
        # Object columns mix landmark decimals and unknown clocks. Python float
        # reconstructs the original decimal exactly enough for a same-frame cutoff.
        rows[c] = rows[c].map(lambda v: float(v) if v != "" else np.nan)
    # Blank source background is encoded as unreported by the original preparation's concat step.
    if "background" in rows:
        rows["background"] = rows.background.replace("", "unreported")
    categories = ["site", "line", "agent_name"] + (
        ["background"] if "background" in rows else []
    )
    levels = {
        c: sorted(set(rows[c].fillna("unreported").astype(str))) for c in categories
    }
    source = json.loads((root / "early_dynamics.json").read_text())
    checked = 0
    cells = 0
    future_pairs = 0
    max_diff = 0.0
    cut_counts = 0
    with np.load(root / "features.npz") as z:
        full = z["full"]
        shape = z["shape"]
        native = z["native"]
        names = z["names"].tolist()
    for group, idx in rows.groupby(
        ["study", "acquisition", "field"], sort=True
    ).indices.items():
        name = "/".join(group)
        frame = rows.iloc[idx]
        t = frame.final_early_hours.to_numpy()
        checkpoints = source["fields"][name]
        for j, r in enumerate(checkpoints):
            cutoff = r["decision_cutoff_hours"]
            completed = np.zeros(len(t), bool) if cutoff is None else t <= cutoff
            if int(completed.sum()) != r["available_tracks"]:
                raise ValueError(
                    f"{name} cutoff {cutoff}: {completed.sum()} physical peers versus {r['available_tracks']} issued"
                )
            cut_counts += 1
            if cutoff is None or j not in {
                0,
                len(checkpoints) // 2,
                len(checkpoints) - 1,
            }:
                continue
            # Reissue the exact focal decisions on this field after all later-starting cells have been removed.
            chosen = np.flatnonzero(completed)
            local = frame.iloc[chosen]
            at_end = t[chosen] == cutoff
            if not at_end.any():
                raise ValueError("Snapshot has no physical decision")
            n, h, x, _ = strict_features(local, factor_levels=levels)
            original = idx[chosen[at_end]]
            for subset, target in [
                (h[at_end], shape[original]),
                (x[at_end], full[original]),
                (np.column_stack([n[k][at_end] for k in names]), native[original]),
            ]:
                np.testing.assert_allclose(subset, target, atol=2e-10, rtol=2e-10)
                max_diff = max(max_diff, float(np.max(abs(subset - target))))
            cells += int(at_end.sum())
            checked += 1
            future_pairs += int(at_end.sum() * (~completed).sum())
    record = {
        "checked_field_snapshots": checked,
        "all_snapshot_rosters_verified": cut_counts,
        "decisions_reissued": cells,
        "physically_later_peer_pairs_removed": future_pairs,
        "maximum_absolute_feature_difference": max_diff,
        "numeric_sha256": digest(root / "features.npz"),
        "original_rows": digest(root / "model_rows.csv.gz"),
        "unknown_clock_policy": "unknown physical chronology prohibits borrowing another track",
    }
    immutable(root / "chronology_validation.json", record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(review(a.root))
