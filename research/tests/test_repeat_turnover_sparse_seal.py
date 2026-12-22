import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_score import validate_registry


def test_seal_requires_actual_sources_and_each_public_forecast_even_if_not_listed():
    with pytest.raises(ValueError, match="omits"):
        validate_registry({"sha256": {"early_release.json": "irrelevant"}})
