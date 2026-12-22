import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_duplicates import group_records


def test_source_audit_matches_reversed_axes_and_distinguishes_single_dose_changes():
    raw = np.arange(20, dtype=float)
    flipped = raw[
        [0, 3, 5, 1, 6, 2, 4, 7, 11, 12, 13, 8, 9, 10, 17, 18, 19, 14, 15, 16]
    ]
    different = flipped.copy()
    different[-1] += 0.00000001
    records = dict(
        x=np.stack((raw, flipped, different)),
        ids=np.array(["one", "two", "three"]),
        line=np.array(["A", "B", "B"]),
        pair=np.array(["p", "p", "p"]),
        anchor=np.array([True, False, False]),
    )
    report = group_records(records)
    assert report["distinct_normalized_recorded_orientation_or_flip"] == 2
    assert report["cross_role_groups"] == 1
    assert [r["id"] for r in report["groups"][0]] == ["one", "two"]
