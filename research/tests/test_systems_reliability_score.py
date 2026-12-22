"""Protocol tests with synthetic data only."""
import gzip
import json

import numpy as np
import pytest

from scripts import systems_reliability_score as scoring
from vhcell.systems_field import build_field


def labels():
    return [*scoring.CONTROLS] + ["renewal", "zero"] + [f"old{j}" for j in range(169)]


@pytest.mark.parametrize("quality", [0., .25, 1., .49, .55555])
def test_formula_identity_at_boundaries(quality):
    names, spec = build_field(labels())
    parts, removed = scoring.groups(spec, quality)
    assert len(names) == 55777 and len(parts["field"]) == 55200
    assert len(parts["own_pairs"]) == 576 and len(parts["single"]) == 192
    assert len(parts["older"]) == 43776 and len(parts["old_single"]) == 171
    assert len(parts["current"]) == 651 and len(parts["cross"]) == 10773
    assert sorted(parts["older"] + parts["current"] + parts["cross"]) == parts["field"]
    assert sorted(parts["corrected"] + removed) == parts["field"]
    assert sorted(parts["corrected_single"] + parts["corrected_pair"]) == parts["corrected"]
    assert names.index("no_reference") in parts["corrected"]
    assert names.index("50%:conservative+no_reference") in parts["corrected"]
    excluded = {names[k] for k in removed}
    if quality == 0:
        assert excluded == {"conservative", "quality_weight"} | {
            str(k)+"%:conservative+quality_weight" for k in (25,50,75)}
    elif quality == .25:
        assert {"equal_weight", "reverse_weight","50%:conservative+responsive"} <= excluded
    elif quality == 1:
        assert {"responsive", "quality_weight"} <= excluded
    else:
        assert not excluded


def test_near_equality_is_not_symbolic_equality():
    assert not scoring.copy_of_nominee(3,3,1.,np.nextafter(.25,0.))
    assert scoring.copy_of_nominee(1,2,.75,.0625)
    assert not scoring.copy_of_nominee(1,2,.25,.0625)


def test_branch_reconstruction_and_full_axis():
    valid = np.array([True,False,True])
    p = np.zeros((193,3))
    q = .44
    w = np.sqrt(q)
    for k, alpha in enumerate([w, 0., 1., .5, q, 1-w]):
        p[k] = (1-alpha)*np.array([.5,0.,-.25]) + alpha*np.array([1.,0.,.5])
    info = dict(quality=q,weight=w,precision=1e-6)
    scoring.equations(p, valid, info)
    p[4,0] += .003
    with pytest.raises(ValueError):
        scoring.equations(p,valid,info)
    with pytest.raises(ValueError):
        scoring.equations(p,valid,{**info,"weight":0.})


def test_paired_eligibility_locked_across_omissions():
    valid = np.array([True,True,False,True])
    pairs = np.array([[1.,2.,3.],[np.nan]*3,[1.,1.,1.],[2.,1.,-3.]])
    y = pairs.mean(1)
    panels = scoring.paired_panels(y, pairs, valid)
    assert list(panels) == ["primary","omit1","omit2","omit3"]
    for target,mask in panels.values():
        np.testing.assert_array_equal(mask,[True,False,False,True])
        assert np.isfinite(target[mask]).all()
    np.testing.assert_array_equal(panels["omit2"][0][mask],[2.,-.5])
    for altered in (pairs[::-1],np.nan_to_num(pairs),pairs[:,:2]):
        with pytest.raises(ValueError):
            scoring.paired_panels(y,altered,valid)


def test_joint_record_excludes_other_outcome():
    dummy = dict(study=668,method="reliability",plan=scoring.ISSUE,
                 forecasts={k:{} for k in ("Boston","EMBL","Turku")})
    scoring.check_joint(dummy)
    with pytest.raises(ValueError):
        scoring.check_joint({**dummy, "forecasts":{"Boston":{}, "EMBL":{}}})
    with pytest.raises(ValueError):
        scoring.check_joint({**dummy,"study":655})


def test_all_fixed_and_reselected(tmp_path):
    p = np.array([[1.,1.],[0.,0.],[2.,2.]])
    names,spec = build_field(["reliability","left","right"])
    groups = dict(field=[1,2,9,10,11],single=[1,2],pair=[9,10,11],own_pairs=list(range(3,9)),
                  corrected=[1,2,9,10,11])
    entry = scoring.assess_panel(tmp_path, "primary", np.array([0.,2.]), p, np.array(["2","1"]),
                                 names, spec, groups, draws=2048)
    rows = {r["comparison"]:r for r in entry["records"]}
    assert rows["field"]["model"] == "reliability"
    assert rows["field"]["gain"] == 0 and rows["field"]["omissions"] == [-1.,-1.]
    assert rows["field"]["lower_97_5"] == -1. and rows["field"]["upper_97_5"] == 0
    assert rows["field"]["lower_pct_97_5"] is None
    assert entry["draws"] == [2048]
    assert set(entry["ties"]["field"]["exact"]) == {names[k] for k in groups["field"]}
    with gzip.open(tmp_path/"primary.csv.gz","rt") as f:
        assert len(f.readlines()) == len(names)+len(groups)
    json.dumps(entry, allow_nan=False)
