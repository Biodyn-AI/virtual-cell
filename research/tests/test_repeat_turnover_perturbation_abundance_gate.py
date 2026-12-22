import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_abundance_score import (
    check_complete_roster,
    combine_external,
)


def test_published_mean_and_median_must_each_survive_final_freeze():
    frozen = ["tabicl/direct/mean", "tabicl/direct/median", "blend/ridge"]
    check_complete_roster(frozen[::-1], frozen)
    with pytest.raises(ValueError, match="registered"):
        check_complete_roster([frozen[0], frozen[0], frozen[2]], frozen)
    with pytest.raises(ValueError, match="registered"):
        check_complete_roster(frozen[1:], frozen)
    with pytest.raises(ValueError, match="registered"):
        check_complete_roster(["tabicl/direct/mode", *frozen[1:]], frozen)


def test_new_banks_keep_the_nominated_forest_and_all_matched_blends():
    methods = {"classical/direct/ridge_32": 0.2, "stack/direct_public_mean": 0.3}
    existing = {
        "ids": np.array(["A", "B"]),
        "anchors": np.array(["Q"]),
        "names": np.array(list(methods)),
        "values": np.array([list(methods.values())] * 2),
    }
    extra = {
        "ids": existing["ids"],
        "anchors": existing["anchors"],
        "names": np.array(["development_forest_96", "forest_768_leaf_6"]),
        "values": np.array([[0.1, 0.2], [-0.2, 0.3]]),
    }
    combined = combine_external(existing, extra)
    columns = dict(zip(combined["names"], combined["values"].T, strict=True))
    np.testing.assert_allclose(columns["abundance/development_forest_96"], [0.1, -0.2])
    np.testing.assert_allclose(columns["blend/forest_768"], [0.15, 0.05])
    np.testing.assert_allclose(columns["blend/public_mean"], [0.2, 0.05])
    extra["ids"] = np.array(["B", "A"])
    with pytest.raises(ValueError):
        combine_external(existing, extra)
