import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_external_score import select, source_roster


def test_confirmatory_selector_uses_both_development_labs_and_tie_by_exact_id():
    loss = {
        "cambridge": {"classical/null/median": 2.0, "a": 1.0, "b": 1.0, "c": 1.8},
        "nagoya": {"classical/null/median": 0.2, "a": 0.19, "b": 0.19, "c": 0.13},
    }
    who, ratios = select(loss)
    assert who == "a" and ratios["a"] == ratios["b"]
    loss["nagoya"].pop("a")
    with pytest.raises(ValueError):
        select(loss)


def test_reference_archive_excludes_all_receiving_institutions():
    sites = source_roster()
    assert len(sites) == 7 and {"swiss", "dundee"}.isdisjoint(sites)
    assert {"dalian", "munich", "padova", "colorado"} <= sites.keys()
