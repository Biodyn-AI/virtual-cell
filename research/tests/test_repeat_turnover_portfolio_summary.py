import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_portfolio_summary import matched_public_budget


def test_reuses_exact_procedure_and_defines_smaller_error_as_improvement():
    methods = ["kumo_large", "kumo_small"]
    errors = {
        "kumo_large/direct/median": 0.20,
        "original_budget/kumo_large/full/direct/median": 0.25,
        "kumo_small/direct/median": 0.26,
        "original_budget/kumo_small/full/direct/median": 0.25,
    }
    rows = matched_public_budget(errors, methods)
    assert rows["kumo_large"]["gain_with_peptides"] == pytest.approx(0.05)
    assert rows["kumo_small"]["gain_with_peptides"] == pytest.approx(-0.01)
    with pytest.raises(KeyError):
        matched_public_budget(errors, ["missing"])
