from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_reconciliation_compares_identity_as_well_as_error():
    from repeat_dense_growth_reconciliation import compare_points

    official = {"ranking": [{"method": "a", "mae": 0.2}, {"method": "b", "mae": 0.3}]}
    assert compare_points(official, {"all_mae": {"b": 0.3, "a": 0.2}}) == (2, 0)
    with pytest.raises(ValueError, match="method field"):
        compare_points(official, {"all_mae": {"c": 0.2, "b": 0.3}})
    with pytest.raises(ValueError, match="error mismatch"):
        compare_points(official, {"all_mae": {"a": 0.2, "b": 0.5}})
