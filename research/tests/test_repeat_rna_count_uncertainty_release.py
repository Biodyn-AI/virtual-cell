import numpy as np
from repeat_rna_count_uncertainty_release import expected
from repeat_rna_splicing_release import compare


def test_full_distinct_forecasts_and_extra_depth_weighted_ablations_are_mandatory():
    assert len(expected("measurement")) == 12
    assert len(expected("conventional")) == 22
    assert len(expected("boosted")) == 12
    assert "depth_weighted/one_pool_residual/catboost" in expected("boosted")
    assert len(expected("kumo_medium")) == 4


def test_joint_review_uses_the_registered_nominee_and_family_alpha():
    names = ["measurement/both_4_corrected", "native/calibrated_two_pool", "control"]
    y = np.array([0.2, 0.3, 0.4, 0.5])
    values = np.column_stack([y, y + 0.08, y + 0.03])
    d = compare(
        y, values, names, np.arange(4), 64, 17, nominee=names[0], alpha=0.05 / (56 * 57)
    )
    assert (
        d["strongest_distinct"] == "control"
        and d["all_competitors"]["ordinary"][0] > 0.0299
    )
    assert d["family_alpha"] == 0.05 / (56 * 57)
