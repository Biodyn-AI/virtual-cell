import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_reconcile import score_agreement


def test_reconcile_requires_all_methods_and_per_series():
    official = {
        "scored": 1,
        "issued": 2,
        "descriptive_mae": {"a": 0.25},
        "per_series": {"A": {"measured": 1, "mae": {"a": 0.25}}},
    }
    independent = {
        "measured": 1,
        "issued": 2,
        "all_mae": {"a": 0.25},
        "per_series": {"A": {"genes": 1, "mae": {"a": 0.25}}},
    }
    assert score_agreement(official, independent) == (2, 0)
    with pytest.raises(ValueError):
        score_agreement(official, independent | {"all_mae": {"b": 0.25}})
    assert score_agreement(
        {"scored": 0, "issued": 2, "per_series": {}}, {"measured": 0, "issued": 2}
    ) == (0, 0)
