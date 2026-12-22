import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_nci_unmeasured import historical_features, components, physical_split


def panel():
    return pd.DataFrame({
        "first": ["1","2","2","1","1"],
        "second": ["2","1","3","2","3"],
        "pair": ["1/2","1/2","2/3","1/2","1/3"],
        "line": ["A","B","A","A","C"],
        "experiment": ["x","y","x","z","w"],
        "plate": ["p","q","r","t","x"],
        "date": ["d","e","d","f","g"],
        "response": [22.,2.,36.,50.,85.],
        "dose_a": [-5.]*5, "dose_b": [-5.]*5,
        "a0":[99.]*5,"b0":[99.]*5,
        "a1":[100.]*5,"b1":[100.]*5,
        "a2":[80.]*5,"b2":[80.]*5,
    })


def test_physical_split_removes_repeated_assay_but_includes_other_lines():
    frame=panel()
    keep=physical_split(frame,np.array([False,False,False,True,True]))
    np.testing.assert_array_equal(keep,[True,True,True,False,True])


def test_pair_and_line_control_never_uses_target_values():
    frame=panel()
    prior=np.array([True,True,True,False,False])
    before=historical_features(frame,prior)
    frame.loc[~prior,"response"]=np.nan
    after=historical_features(frame,prior)
    np.testing.assert_equal(before.to_numpy(),after.to_numpy())
    assert after.loc[3,"pair_growth"]==12
    assert after.loc[3,"cell_b_growth"]==29
    assert after.loc[3,"pair_n"]==2
    assert after.loc[4,"pair_n"]==0


def test_effect_solver_ignores_unmeasured_targets_and_is_finite():
    frame=panel()
    prior=np.array([True,True,True,False,False])
    y=frame.response.to_numpy().copy()
    baseline=np.full(5,20.)
    full=components(frame,prior,baseline)
    frame.loc[~prior,"response"]=np.nan
    blank=components(frame,prior,baseline)
    assert np.isfinite(blank.to_numpy()).all()
    np.testing.assert_allclose(full.to_numpy(),blank.to_numpy())
    assert blank.shape[0]==len(y)


def test_effective_potency_respects_partner_and_never_uses_held_results():
    from repeat_nci_unmeasured import effective_activity
    frame=panel()
    prior=np.array([True,True,True,False,False])
    before=effective_activity(frame,prior)
    frame.loc[~prior,"response"]=np.nan
    after=effective_activity(frame,prior)
    np.testing.assert_equal(before.to_numpy(),after.to_numpy())
    assert after.loc[3,"a_same_date_n"] == 0
    assert after.loc[3,"a_effective"] < 100
    assert after.loc[4,"a_effective"] == 100


def test_exchange_order_reverses_dose_features_without_changing_shared_effects():
    from repeat_nci_combination_neural import exchange_order
    keys = ["a", "b", "dose_a", "dose_b", "adjusted_pair", "a_same_date_n",
            "b_same_date_n", "cell_a_growth", "cell_b_growth", "additive"]
    expected = [1, 0, 3, 2, 4, 6, 5, 8, 7, 9]
    np.testing.assert_equal(exchange_order(keys),expected)


def test_common_stack_keeps_simplex_and_scores_both_sources():
    from repeat_nci_combination_score import stack_weights
    sample = {"nci":np.array([10., 10., 10., 10.]), "left":np.array([0., 0., 2., 2.]),
              "right":np.array([2., 2., 0., 0.])}
    frames = [(sample, np.ones(4), np.array(['A','B','B','B']))]*2
    weights = stack_weights(frames, ['left','right'])
    np.testing.assert_allclose(weights, [.5,.5], atol=1e-5)


def test_paired_competitor_is_reselected_per_draw():
    from repeat_nci_combination_score import margin
    gains=np.array([[0.,2.,-3.],[0.,-4.,1.],[0.,1.,3.]])
    np.testing.assert_equal(margin(gains,0),[-3.,-4.,1.])


def test_sample_assignment_check_collapse_repeats_and_exclude_singleton_pairs():
    from repeat_nci_combination_score import assignment_control
    rows = pd.DataFrame({"pair":["a","a","a","b"],"line":["A","A","B","C"]})
    observed = np.array([3., 5., 8., 99.])
    summary = assignment_control(rows,observed,observed)
    assert summary["pairs"]==1 and summary["cells_and_pairs"]==2
    assert summary["correct"]==0 and summary["random_expected_error"]==2
