import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from competitive_counts import build_prefix, future_change, model_matrix, forecast_model


def test_prefix_interpolates_only_within_real_cached_measurements():
    t=np.arange(0.,100.,3.)
    y=50*2**(t/24)
    def dip(tt,logcounts):
        slope, intercept=np.polyfit(tt, logcounts, 1)
        return slope,0.,tt[0],intercept
    p=build_prefix(t,y,38,dip)
    y[t>36]=0
    assert p==build_prefix(t,y,38,dip)
    assert p["origin"]==36.
    assert p["dip"]==pytest.approx(1.)
    assert p["fit_gap"]==pytest.approx(0.)


def test_scoring_uses_real_support_and_accepts_a_zero_endpoint():
    t=np.array([0.,16.,24.,36.,48.,72.]); y=np.array([40,40,50,55,60,0])
    assert future_change(t,y,48.,60,24)==pytest.approx(-np.log2(61.))
    assert future_change(t,y,36.,55,24) is None


def test_portable_tree_goes_left_at_equality_and_residual_blend_anchors():
    bank={"kind":"tree","base":.1,"trees":[[[0,1.,1,2],[None,.2],[None,.4]]],
          "residual":True,"weight":.5}
    y=forecast_model(bank,np.array([[1.],[2.]]),np.array([.8,-.2]))
    np.testing.assert_allclose(y,[.95,.05])


def test_completed_peers_exclude_current_well_and_unobserved_other_doses():
    from competitive_counts_score import completed
    rows=[dict(screen="s",line="l",plate="p",clock=36,horizon=24,drug="a",dose=d,well=w,y=y)
          for d,w,y in [(1.,"a",1.),(1.,"b",3.),(2.,"c",9.)]]
    out=completed(rows)
    assert out[0]["complete_replicate"]==3.
    assert out[1]["complete_replicate"]==1.
    assert out[2]["complete_neighbor"]==2.
    assert "complete_replicate" not in out[2]


def test_peer_pool_ignores_missing_people_and_applies_self_fallback():
    from competitive_counts import add_peers
    p={k:1. for k in ("dip","r8","r16","r24")}
    assert add_peers(p,[None])["peer_r16"]==1.
    assert add_peers(p,[{k:.5 for k in p},None])["peer_dip"]==.5


def test_cli_group_scope_and_future_guard():
    from competitive_counts_predict import project_plate
    t=[0.,6.,12.,18.,24.,30.,36.,42.]
    def well(name,group,counts):
        return dict(id=name,replicate_group=group,hours=t,counts=counts)
    plate=[well("a","one",[30,31,33,34,36,38,40,2]),well("b","one",[30,32,34,36,38,42,44,900]),
           well("c","two",[30,30,30,30,30,30,30,4])]
    model={"kind":"tree","base":0.,"trees":[],"residual":True,"weight":1.}
    bank={"selected":"residual_tree","models":{"residual_tree":model}}
    dip=lambda tt,yy:(0.,0.,tt[0],yy[-1])
    a=project_plate(plate,36,24,bank,dip)
    assert a[0]["peer_wells"]==1 and a[2]["peer_wells"]==0
    for r in plate:r["counts"][-1]=1e9
    assert a==project_plate(plate,36,24,bank,dip)


def test_postwashout_fit_cannot_see_level_before_exchange_or_held_future():
    from competitive_counts_washout import epoch_growth
    t=np.arange(0.,65.,4.);y=100*2**(t/24)
    a=epoch_growth(t,y,40.,24.,"test")
    y[t<24]=1e6;y[t>40]=1.
    b=epoch_growth(t,y,40.,24.,"test")
    assert a["w16"]==pytest.approx(1.)
    assert a["w16"]==b["w16"]
    assert a["w32"]==b["w32"]


def test_guard_prevents_forecasts_through_a_later_adminstration():
    from competitive_counts_washout import uninterrupted
    assert uninterrupted(36,24,2)
    assert not uninterrupted(36,48,2)
    assert not uninterrupted(36,24,0)


def test_medium_reset_public_predictor_preserves_normalized_scale_and_excludes_future():
    from competitive_counts_predict import project_after_change
    t=list(np.arange(0.,69.,4.))
    y=list(2**(np.asarray(t)/24))
    a=[dict(id="a",hours=t,counts=y)]
    bank={"selected":"p_w16","models":{}}
    dip=lambda tt,zz:(0.,0.,tt[0],zz[-1])
    one=project_after_change(a,48,24,24,bank,dip)[0]
    converted=project_after_change([dict(a[0],counts=list(np.asarray(y)*1000))],48,24,24,bank,dip)[0]
    assert one["log2_change"]==pytest.approx(1.)
    assert one["predicted_count"]*1000==pytest.approx(converted["predicted_count"])
    a[0]["counts"][-1]=1e9
    assert project_after_change(a,48,24,24,bank,dip)[0]==one


def test_direct_challenger_export_reproduces_two_kinds_and_excludes_label_at_prediction():
    from competitive_counts_challengers import fit_direct, predict_direct
    panel=[]
    for i in range(90):
        short=i/90
        panel.append(dict(line="A" if i<40 else "B",p_w8=short,p_w16=short/2,p_w32=short/3,
                          w8=short+.01,age=24.,y=short))
    for kind in ("ridge","tree"):
        m=fit_direct(panel,kind,0)
        before=predict_direct(m,panel)
        assert before[-1]>before[0]
        assert np.allclose(before,predict_direct(m,[dict(r,y=-100.) for r in panel]))


def test_sparse_visit_aggregation_preserves_counting_volume_and_finishing_timestamp():
    from competitive_counts_sparse import daily_visits, sparse_rates
    def r(hour,count,sample,dilute=""):
        return dict(time=str(hour/24),count=str(count),sample1=str(sample),sample2="0.1",dilute1=dilute)
    t,y=daily_visits([r(0,40,.2,"0.5"),r(.25,20,.2),r(24,30,.1),r(48,60,.1),r(72,120,.1)])
    np.testing.assert_allclose(t,[0.,23.75,47.75,71.75])
    np.testing.assert_allclose(y,[1000.,3000.,6000.,12000.])
    assert sparse_rates(t,y,71.75,1e8)["median3"]==pytest.approx(1.)


def test_sparse_endpoint_needs_an_observation_within_the_declared_tolerance():
    from competitive_counts_sparse import endpoint
    assert endpoint(np.array([0,23,46,67]),23,48)==3
    assert endpoint(np.array([0,23,46,66]),23,48) is None


def test_logistic_projection_recovers_a_known_capacity_curve_without_future_observations():
    from competitive_counts_capacity import density_change
    t=np.arange(0.,73.,4.)
    y=100/(1+3*np.exp(-.024*t))
    for window in ("last3",16):
        got=density_change(t,y,36,24,100.,window,"logistic")
        assert got==pytest.approx(np.log2(y[15]/y[9]))
        y[-1]=99.
        assert density_change(t,y,36,24,100.,window,"logistic")==got


def test_source_logistic_nls_recovers_the_published_prefix_form():
    from competitive_counts_warsaw import paper_logistic
    t=np.arange(0.,74.,4.)
    y=100/(1+np.exp((37.2-t)/9.2))
    y[t>36]=0
    p=paper_logistic(t,y,36,24)
    assert p==pytest.approx(np.log2(100/(1+np.exp((37.2-60)/9.2))/y[9]),abs=1e-6)


def test_history_reference_requires_exact_documented_time_and_dose():
    from competitive_counts_predict import with_matched_history
    wells=[dict(id="a",hours=[0.,12.,24.,36.],counts=[10.,12.,16.,20.])]
    forecasts=[dict(id="a",eligible=True,origin=36.,horizon=24,model="epoch",log2_change=0.,predicted_count=20.)]
    registry={"MCF7|75.0|36|24":[1.,.2]}
    out=with_matched_history(wells,forecasts,"MCF7",75.,36.,24,24.,registry)
    assert out[0]["predicted_count"]==40. and out[0]["prefix_forecast"]==forecasts[0]
    with pytest.raises(ValueError,match="exact"):
        with_matched_history(wells,forecasts,"MCF7",74.,36.,24,24.,registry)
    with pytest.raises(ValueError,match="24"):
        with_matched_history(wells,forecasts,"MCF7",75.,36.,24,36.,registry)
