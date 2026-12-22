import numpy as np
import pytest
from repeat_morphology_mass_gate import check


def test_prediction_field_must_cover_both_labs_and_late_scale():
    roster = ["a", "b"]
    names = ["candidate", "rival"]
    v = np.array([[0.2, 0], [0.1, 0]])
    check(roster, roster, names, v, np.exp2(v) * 10, "candidate", np.array([10, 10]))
    with pytest.raises(ValueError):
        check(
            roster,
            ["a", "a"],
            names,
            v,
            np.exp2(v) * 10,
            "candidate",
            np.array([10, 10]),
        )
    with pytest.raises(ValueError):
        check(roster, roster, names, v, np.exp2(v) * 9, "candidate", np.array([10, 10]))


def test_training_requires_bound_issued_roster(tmp_path):
    import json

    from repeat_dry_mass_source import digest
    from repeat_morphology_mass_gate import authorized_enrollment

    registry, rows = tmp_path / "registry.json", tmp_path / "issued.csv"
    registry.write_text("{}")
    rows.write_text("track_id\nx\n")
    receipt = tmp_path / "enrollment.json"
    receipt.write_text(
        json.dumps(
            {"source_registry_sha256": digest(registry), "issued_sha256": digest(rows)}
        )
    )
    authorized_enrollment(registry, rows, receipt)
    rows.write_text("track_id\ny\n")
    with pytest.raises(ValueError):
        authorized_enrollment(registry, rows, receipt)
