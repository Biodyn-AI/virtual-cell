import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_roster import group_panel


def test_ms1_and_ms2_preserve_unavailable_series_and_share_canonical_roles():
    group = {"gene": np.array(["A", "B", "C"]), "physical": np.array(list("ABC"))}
    for level, old in [
        (1, [[np.nan, 0.6, 0.9], [np.nan] * 3, [0.2] * 3]),
        (2, [[1.0, 0.5, 0.8], [0.5] * 3, [0.2] * 3]),
    ]:
        group[f"ms{level}_old"] = np.array(old)
        measured = np.isfinite(old)
        for key in ["light", "heavy", "groups"]:
            group[f"ms{level}_{key}"] = np.where(
                measured, 1, 0 if key == "groups" else np.nan
            )
    p = group_panel(group, 1, {"A"}, {"C"})
    np.testing.assert_array_equal(p["ids"], ["A", "C"])
    np.testing.assert_array_equal(p["anchor"], [role("A"), role("C")])
    np.testing.assert_array_equal(p["novel_to_prior_assays"], [False, False])
    assert np.isnan(p["early"][0, 0])
    assert p["source_group_count"][0, 0] == 0
    assert "peptides" not in p
    p2 = group_panel(group, 2, {"A"}, {"C"})
    assert p2["novel_to_prior_assays"].tolist() == [False, True, False]
    group["ms2_groups"][0, 1] = 0
    with pytest.raises(ValueError):
        group_panel(group, 2, {"A"}, {"C"})
