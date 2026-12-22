import numpy as np
import pandas as pd
import pytest
from repeat_turnover_matched_envelope import matched_estimates


def test_matches_modified_sequence_and_charge_and_calibrates_pure_anchors():
    mono = pd.DataFrame(
        {
            "sequence": ["AMK"] * 3 + ["AM[15.99]K"] * 3,
            "charge": [2] * 6,
            "proportion": [0, 25, 100] * 2,
            "m0_obs": [0.8, 0.7, 0.4, 0.6, 0.5, 0.2],
        }
    )
    envelope = pd.DataFrame(
        {
            "sequence": ["AMK"] * 3,
            "charge": [2] * 3,
            "proportion": [100, 0, 25],
            "fs_d2o": [0.9, 0.1, 0.3],
        }
    )
    calibrators = {
        "sequence": np.array(["AMK", "AM[15.99]K"]),
        "charge": np.array([2, 2]),
        "zero_m0": np.array([0.8, 0.6]),
        "expected": np.array([0.5, 0.5]),
        "pure_standard": np.array([0.5, 2 / 3]),
        "half_blend": np.array([0.5, 7 / 12]),
    }
    rows, fore = matched_estimates(mono, envelope, calibrators)
    assert rows.sequence.tolist() == ["AMK"]
    assert fore["pure_standard"][0] == pytest.approx(0.75)
    assert fore["envelope_adjusted"][0] == pytest.approx(0.75)
    assert fore["published_envelope"][0] == pytest.approx(0.7)
    assert fore["pure_and_published"][0] == pytest.approx(0.725)
    with pytest.raises(ValueError, match="Duplicate"):
        matched_estimates(mono, pd.concat([envelope, envelope]), calibrators)
