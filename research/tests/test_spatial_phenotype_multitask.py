import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_phenotype_multitask import arrangement, field_spacing, spacing_contrast


def test_second_neighbor_excludes_self_and_coincident_coordinates():
    # Distances for 0, 0, 1, 3 are 3, 3, 1, 3, including repeated other nuclei.
    raw, normalized = field_spacing([(0,0), (0,0), (1,0), (3,0)])
    assert raw == 3
    assert normalized == pytest.approx(3 / (.5*(1408*1040/4)**.5))
    assert field_spacing([(0,0), (1,0)])[0] == 1344


def test_shared_spacing_preserves_negative_and_opposed_effects():
    negative = {"EGF": -.2, "OSM": -.5, "TGFB": -.1}
    assert arrangement("EGF_OSM_TGFB", negative, "shared") == pytest.approx(-.4)
    opposite = {**negative, "OSM": .5}
    assert arrangement("EGF_OSM", opposite, "shared") == pytest.approx(.3)


def test_baseline_correction_and_density_only_scale():
    assert spacing_contrast({1: 8., 49: 4.}, {1: 4., 49: 4.}, True) == -1
    assert spacing_contrast({1: 8., 49: 4.}, {1: 4., 49: 4.}, False) == 0


def test_background_matched_increment_uses_pair_differences():
    from review_phenotype_multitask import incremental_errors

    # A common batch effect of ten cancels from each culture's paired increment.
    intervals = {"EGF": {"A": 10., "B": 1.}, "EGF_TGFB": {"A": 10.5, "B": 1.5}}
    predictions = {"EGF": .2, "EGF_TGFB": .6}
    report = incremental_errors(intervals, predictions, (("EGF", "EGF_TGFB"),))
    assert report["equal_group_MAE"]["same_background"] == .5
    assert report["equal_group_MAE"]["donor_increment"] == pytest.approx(.1)
