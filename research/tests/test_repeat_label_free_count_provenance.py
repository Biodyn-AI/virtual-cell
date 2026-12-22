import pytest
from repeat_label_free_count_provenance import validate_physical


def test_held_count_cannot_enter_source_receipt():
    row = {"role": "held", "field": "f"}
    obs = {"role": "held", "field": "f", "pixel_sha256": "0" * 64}
    validate_physical(row, obs)
    with pytest.raises(ValueError):
        validate_physical(row, dict(obs, calibration_count=1))
    with pytest.raises(ValueError):
        validate_physical(row, dict(obs, role="calibration"))
