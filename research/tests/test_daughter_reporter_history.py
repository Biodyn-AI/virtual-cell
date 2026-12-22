from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_phase_summary_keeps_observed_zero_and_excludes_unobserved_frames():
    from daughter_reporter_source import window_pair
    cdk = np.ones(36)
    phase = np.arange(36, dtype=float)
    phase[16:21] = 0
    cdk[16:18] = 0
    current, previous = window_pair(phase, cdk, 20)
    assert current == 0
    assert previous == 3
    phase[21:] = 999
    assert window_pair(phase, cdk, 20) == (current, previous)
    cdk[18] = 0
    assert window_pair(phase, cdk, 20)[0] is None


def test_future_mitosis_changes_target_only_and_observation_loss_is_explicit():
    from daughter_reporter_source import decision_rows
    cdk = np.ones(207)
    phase = np.linspace(0,1,207)
    def at9(mitosis):
        return next(r for r in decision_rows("MEKi",3,-2,mitosis,cdk,phase) if r["hour"] == 9)
    split,unsplit = at9(13),at9(None)
    assert split["y"] and not unsplit["y"]
    assert {k:v for k,v in split.items() if k!="y"} == {k:v for k,v in unsplit.items() if k!="y"}
    cdk[5*(12+15)] = 0
    assert not at9(None)["resolved"]
    assert at9(20)["resolved"]


def test_apc_and_cdk_sheets_require_the_same_lineage():
    from daughter_reporter_source import agree
    a = tuple([1]+[0]*208+[-3.,14.,"NaN"])
    agree(a,a)
    with pytest.raises(ValueError):
        agree(a,(*a[:-2],14.2,"NaN"))


def test_time_interpolation_reproduces_original_ridge_at_training_knots():
    from daughter_reporter_history import design
    from rb_cdk2_comparators import ridge_matrix
    rows=[dict(age=10+t/2,hour=t,active=True,cdk2=1.3,prior_cdk2=1.,apc=.2,prior_apc=.1)
          for t in (0,6,12,18)]
    assert np.allclose(design(rows,"level",True,True),ridge_matrix(rows,True,True,True))
    early={**rows[0],"hour":0};late={**early,"hour":6};half={**early,"hour":3}
    assert np.allclose(design([half],"level",True,True),
                       design([early,late],"level",True,True).mean(axis=0))


def test_history_matrices_do_not_use_outcomes_or_future_flags():
    from daughter_reporter_history import design
    rows=[dict(age=12,hour=3,active=True,cdk2=1.3,prior_cdk2=.9,apc=.3,prior_apc=.8)]
    for method in ("age","level","velocity","paired","paired_velocity"):
        assert np.array_equal(design(rows,method,True,False),
                              design([{**rows[0],"y":1,"resolved":False}],method,True,False))
