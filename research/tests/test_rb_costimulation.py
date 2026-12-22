from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_reporter_maps_all_arms_through_egf_only_anchors():
    from simulate_rb_costimulation import shared_scale
    assert shared_scale([2, 8, 10], [2, 6], [5, 75]).tolist() == [5., 110., 145.]
    with pytest.raises(ValueError):
        shared_scale([3], [2, 2], [5, 75])


def test_same_egf_condition_removes_only_the_shared_shape_error():
    import numpy as np
    from score_rb_costimulation import assess
    single = np.array([0., 10., 20.])
    curves = {"cell": {"none": single, "insulin": single + 2, "IGF1": single - 1}}
    obs = {"none": [0, 18, 20], "insulin": [2, 20, 22], "IGF1": [0, 18, 20]}
    scores = assess(curves, np.array([0,1,10]), obs)["methods"]["cell"]
    assert scores["MAE_pp"]["none"] == 8
    assert scores["conditional_combination_MAE_pp"] == {"insulin": 0., "IGF1": 1.}
