from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_location_requires_reliable_evidence_for_every_main_location():
    from review_myc_reference_properties import location_class
    row = {"Main location":"Nucleoplasm;Nuclear bodies", "Enhanced":"Nucleoplasm",
           "Supported":"", "Approved":"Nuclear bodies"}
    assert location_class(row) is None
    assert location_class(row, allow_approved=True) == "nuclear"
    assert location_class({**row, "Main location":"Cytosol;Nucleoplasm", "Enhanced":"Cytosol;Nucleoplasm"}) is None
    assert location_class({**row, "Main location":"Cytosol", "Enhanced":"Cytosol"}) == "cytosol"
    assert location_class({**row, "Main location":""}) is None


def test_turnover_uses_exact_accession_two_fits_and_sensitivity_gate():
    from review_myc_reference_properties import half_life
    record = {"accession":"P12345", "fits": {
        "A":{"usable":True, "R2":0.81, "half":2}, "B":{"usable":True, "R2":0.8, "half":8}}}
    assert half_life(record, "P12345") == pytest.approx(4)
    assert half_life(record, "P12345-2", relaxed=True) is None
    record["fits"]["B"]["R2"] = 0.79
    assert half_life(record, "P12345") is None
    assert half_life(record, "P12345", relaxed=True) == pytest.approx(4)
    record["fits"]["B"]["usable"] = False
    assert half_life(record, "P12345", relaxed=True) == pytest.approx(2)


def test_extreme_quarters_include_ties_and_avoid_sparse_sets():
    from review_myc_reference_properties import extreme_quarters
    assert extreme_quarters(dict(a=1,b=1,c=3,d=4,e=5,f=6,g=7,h=8)) == (["a","b"],["g","h"])
    assert extreme_quarters(dict(a=1,b=1,c=3,d=4)) == (["a","b"],["d"])
    assert extreme_quarters(dict(a=1,b=2)) == ([],[])


def test_class_offset_and_target_residual_are_computed_on_log_scale():
    from review_myc_reference_properties import summarize
    record = summarize(["x", "y"], {"x":1, "y":4}, 4)
    assert record["median_fold"] == pytest.approx(2)
    assert record["MYC_remaining_fold"] == pytest.approx(2)
    assert record["omission_median_fold_range"] == pytest.approx([1,4])
    assert record["robust_half_gap"] is False
    assert summarize(["y"], {"y":4}, 4)["robust_half_gap"] is None
    assert summarize([], {}, 4)["median_fold"] is None
