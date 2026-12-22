from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ucla_npc_score import score


def inputs():
    # The target and gene order deliberately differ between the two data sources.
    forecast = dict(
        methods=np.array(["primary", "unchanged"]),
        targets=np.array(["TCF7L2", "TP53"]),
        genes=np.array(["A", "B", "TP53", "C", "D", "other_guide"]),
        predictions=np.array([[[1, 0, 123, -1, 20, 42], [-1, 0, 123, 1, -20, 42]],
                              [[0] * 6, [0] * 6]], dtype=float),
    )
    group = [[1, 500, 0, -1, 77, 100, 99], [-1, 200, 0, 1, 93, 110, 19]]
    observation = dict(
        groups=np.array(["s1", "s2", "s3"]),
        targets=np.array(["TP53", "TCF7L2"]),
        genes=np.array(["C", "D", "B", "A", "D", "TP53", "other_guide"]),
        observed=np.array([group, group, group], dtype=float),
        n_controls=np.array([25, 25, 9]),
        n_treated=np.array([[24, 12], [12, 11], [25, 25]]),
        excluded_targets=np.array(["TP53", "TCF7L2", "other_guide"]),
    )
    return forecast, observation


def test_common_axis_exclusions_direction_and_replicate_reference():
    f, obs = inputs()
    out = score(f, obs, "primary", "well")
    assert out["gene_count"] == 3
    assert out["methods"]["primary"]["mae"] == 0
    assert out["methods"]["primary"]["identity_margin"] == pytest.approx(2)
    assert out["methods"]["unchanged"]["identity_margin"] == 0
    assert out["reference"]["mae"] == 0
    assert out["primary_wins_both"]
    assert len(out["methods"]["primary"]["groups"]) == 4


def test_target_balancing_and_no_capture_as_biological_reference():
    f, obs = inputs()
    obs["n_treated"][1, 0] = 9
    obs["observed"][0, 0, 0] += 3
    out = score(f, obs, "primary", "capture")
    assert out["methods"]["primary"]["mae"] == pytest.approx(0.5)
    assert out["reference"] is None
    assert score(f, obs, "primary", "well")["reference"] is None


def test_reference_excludes_held_well_and_rejects_missing_target():
    f, obs = inputs()
    obs["observed"][0, 0, 0] += 3
    assert score(f, obs, "primary", "well")["reference"]["mae"] == pytest.approx(0.5)
    obs["n_treated"][:, 0] = 9
    with pytest.raises(ValueError, match="eligible"):
        score(f, obs, "primary", "well")
