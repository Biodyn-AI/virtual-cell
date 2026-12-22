import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phenotype_multitask import count_combination, matched_effects, projection, summarize_scores


def test_two_mitogens_and_tgfb_have_explicit_sources():
    donor = {"EGF": 1, "OSM": .6, "TGFB": .7}
    assert count_combination("EGF_OSM_TGFB", donor, "shared") == pytest.approx(.7)
    assert count_combination("EGF_OSM_TGFB", donor, "additive") == pytest.approx(1.3)
    assert count_combination("OSM_TGFB", donor, "shared") == pytest.approx(.3)
    with pytest.raises(ValueError):
        count_combination("TGFB", donor, "shared")


def test_field_wells_are_pooled_before_the_culture_ratio():
    readings = {"A": {"PBS": [1, 3], "HGF": [4]}, "B": {"PBS": [4], "HGF": [4]}}
    assert matched_effects(readings, "HGF", "count") == {"A": 1., "B": 0.}
    with pytest.raises(ValueError):
        matched_effects({"A": {"PBS": [4]}}, "HGF", "count")


def test_no_signal_calibration_is_unidentified_and_signed_effect_is_retained():
    assert projection(6, 4, 2, .5) == pytest.approx(1.)
    assert projection(1, 4, 2, .5) == pytest.approx(-.25)
    with pytest.raises(ValueError):
        projection(2, 2, 2, .5)


def test_equal_weight_per_clock_not_per_well_or_per_available_replicate():
    scored = summarize_scores({"24": {"A": 0, "B": 0}, "48": {"A": 2}},
                              {"24": {"flat": 0}, "48": {"flat": 0}})
    assert scored["equal_group_MAE"]["flat"] == 1
