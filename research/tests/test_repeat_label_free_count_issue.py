import numpy as np
import pytest
from repeat_label_free_count_issue import verify_forecasts


def test_held_forecast_roster_requires_unique_ids_and_nominee(tmp_path):
    p = tmp_path / "bank.npz"
    np.savez(p, ids=["x", "z"], names=["m", "r"], values=np.ones((2, 2)))
    assert verify_forecasts(p, ["x", "z"], "m") == ["m", "r"]
    with pytest.raises(ValueError):
        verify_forecasts(p, ["z", "x"], "m")
    with pytest.raises(ValueError):
        verify_forecasts(p, ["x", "z"], "absent")
    np.savez(p, ids=["x", "z"], names=["m", "r"], values=[[1, 2], [-1, 3]])
    with pytest.raises(ValueError):
        verify_forecasts(p, ["x", "z"], "m")


def test_source_subset_must_respect_site_roles_and_sealed_registry(tmp_path):
    import json

    from repeat_label_free_count_issue import digest, selected_rows

    roster = tmp_path / "source_roster.json"
    rows = [
        {"site": "Wageningen", "field": "A1", "role": "calibration"},
        {"site": "Wageningen", "field": "C7", "role": "held"},
    ]
    roster.write_text(json.dumps(rows))
    cut = tmp_path / "qualified.json"
    out = {
        "registry_sha256": digest(roster),
        "eligible": ["C7"],
        "eligible_calibration": [],
        "eligible_held": ["C7"],
    }
    cut.write_text(json.dumps(out))
    assert selected_rows(tmp_path, "Wageningen", cut) == [rows[1]]
    with pytest.raises(ValueError):
        selected_rows(tmp_path, "Seattle", cut)
    cut.write_text(json.dumps(dict(out, eligible_held=["A1"])))
    with pytest.raises(ValueError):
        selected_rows(tmp_path, "Wageningen", cut)
