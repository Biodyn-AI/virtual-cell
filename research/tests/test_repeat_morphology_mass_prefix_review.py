import csv

import pandas as pd
import pytest
from repeat_morphology_mass_prefix_review import audit_york


def test_original_york_geometry_is_verified_only_at_five_early_frames(tmp_path):
    source = tmp_path / "well.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["instrument export"])
        writer.writerow(
            [
                "Tracking ID",
                "Frame",
                "Position X (µm)",
                "Position Y (µm)",
                "Dry Mass (pg)",
                "Area (µm²)",
            ]
        )
        for frame in [1, 6, 11, 16, 21]:
            writer.writerow([3, frame, 4, 5, 6, 7])
        writer.writerow([3, 81, "held", "held", "held", "held"])
    row = {"native_id": 3, "origin_frame": 1}
    for i in range(5):
        row.update({f"x{i}": 4, f"y{i}": 5, f"mass{i}": 6, f"area{i}": 7})
    assert audit_york(source, pd.DataFrame([row])) == 5
    with pytest.raises(ValueError, match="geometry"):
        audit_york(source, pd.DataFrame([row | {"area3": 8}]))
