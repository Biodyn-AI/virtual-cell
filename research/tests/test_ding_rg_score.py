import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ding_rg_score import score


def test_balanced_multiway_identity_donor_reference_and_common_eligibility():
    base = np.eye(4)
    names = np.array(["a", "b", "c", "d"])
    f = dict(genes=names, targets=names, methods=np.array(["npc_calibrated", "unchanged", "raw"]),
             predictions=np.stack([base, base * 0, 2 * base]))
    obs = dict(genes=names[::-1], targets=names[::-1], groups=np.array(["individual2", "individual1"]),
               observed=np.stack([base[::-1, ::-1], base[::-1, ::-1]]),
               n_controls=np.array([20, 30]), n_treated=np.array([[50] * 4, [9, 10, 40, 50]]),
               excluded_targets=np.array([], dtype=str))
    # The test target names and the RNA names must be distinct, as in the real mapped panels.
    f["genes"] = np.array(["W", "X", "Y", "Z"])
    obs["genes"] = f["genes"][::-1]
    obs["excluded_targets"] = names
    out = score(f, obs)
    assert out["targets"] == ["a", "b", "c"]
    assert out["methods"]["npc_calibrated"]["mae"] == 0
    assert out["methods"]["npc_calibrated"]["identity_margin"] == pytest.approx(4 / 3)
    assert out["methods"]["unchanged"]["identity_margin"] == 0
    assert out["measured_other_donor"]["mae"] == 0
    assert out["primary_wins"]
    obs["observed"][1, -1, -1] += 2
    assert score(f, obs)["measured_other_donor"]["mae"] == pytest.approx(0.5 / 3)
    obs["n_controls"][0] = 9
    with pytest.raises(ValueError, match="two"):
        score(f, obs)
