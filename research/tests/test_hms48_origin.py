from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_hidden_pool_recovers_synthetic_trajectory_and_preserves_last_count():
    from hms48_origin import visible_curve
    t=np.array([1.5,4.,8.,12.5,20.])
    r=np.log(2)/19
    values=100*np.exp(r*(t-t[0]))*(1+2*(-np.expm1(-(t-t[0])*np.log(2)/12)))
    predicted, amp=visible_curve(t,values,[20.,39.5],r,12.)
    assert amp == pytest.approx(2.,rel=2e-6)
    assert predicted[0] == pytest.approx(values[-1])
    assert predicted[-1] == pytest.approx(100*np.exp(r*38)*(1+2*(1-2**(-38/12))),rel=2e-6)


def test_slow_or_capped_curves_do_not_invent_recruitment():
    from hms48_origin import visible_curve
    t=[0.,6.,12.];r=np.log(2)/20
    pred,amp=visible_curve(t,[100,100,100],[24],r,12.)
    assert amp==0
    assert pred[0]==pytest.approx(100*np.exp(12*r))
    _,amp=visible_curve(t,[100,220,340],[24],r,12.,max_amplitude=.25)
    assert amp==pytest.approx(.25)


def test_bound_counts_share_of_later_positives_outside_one_division():
    from hms48_origin import excess
    assert excess(100,250)==pytest.approx(.2)
    assert excess(100,150)==0
    assert excess(0,10)==1


def test_rate_uses_actual_unequal_acquisition_clocks():
    from hms48_origin import trailing_rate
    times=[0,3,7,11];counts=[10,10,20,40]
    assert trailing_rate(times,counts,4)==pytest.approx(np.log(2)/4)
    assert trailing_rate(times,counts,8)==pytest.approx(np.log(4)/8)


def test_paired_camera_summary_keeps_wells_equal_and_rank_changes_separate():
    from hms48_origin_wells import panel
    steps={1.:{"A":[2.,10.],"B":[6.,12.]},3.:{"A":[14.,4.],"B":[7.,15.]}}
    summary=panel(steps)
    assert summary["rank_low"]==[4.,5.5]
    assert summary["row0"]==[4.,10.5]
    assert summary["mean"]==[7.5,10.]
    assert summary["first_gt_second"]==1


def test_bound_identifies_earliest_pair_and_reports_matched_well_incidence():
    from hms48_origin_wells import bounds
    steps={1.:{"A":[10],"B":[10]},3.:{"A":[18],"B":[24]},5.:{"A":[21],"B":[29]},10.:{"A":[31],"B":[36]}}
    out=bounds(steps)
    assert out["initial"]["interval"]==[1.,5.]
    assert out["initial"]["wells_exceeding"]==2
    assert out["initial"]["mean_excess_fraction"]==pytest.approx(.2)


def test_density_solve_inverts_logistic_flow_and_handles_fast_growth():
    from hms48_origin_late import project, inferred_capacity
    rate=np.log(2)/18
    second=project(100,24,rate,5000)
    assert inferred_capacity(100,second,24,rate)==pytest.approx(5000)
    assert inferred_capacity(100,400,24,rate) is None
    assert project(second,12,rate,None)==pytest.approx(second*np.exp(12*rate))


def test_low_dose_selection_uses_observed_concentration_and_named_well_means():
    from hms48_origin_lowdose import minimum_series
    rows=[["P","2","A","D","0.01","2"],["P","2","A","D","0.01","6"],
          ["P","2","B","D","0.01","10"],["P","2","C","D","1","100"],
          ["P","2","Z","-","0","15"]]
    out,levels=minimum_series(rows,24)
    assert levels=={"D":.01}
    assert out["P"]["D"]["counts"]==[7.]
    assert out["P"]["D"]["well_ids"]==["A","B"]


def test_public_forecasts_reproduce_registered_early_and_late_predictions():
    from hms48_origin_predict import predict_early, predict_late
    from lineage_clock import load
    base=Path(__file__).resolve().parents[1]/"results"
    view=load(base/"hms_vehicle_growth_prefix.json.gz")["recordings"]["20310"]
    locked=load(base/"hms48_origin_scores.json.gz")
    assert predict_early(view["hours"],view["counts"],base)["predicted_count"] == pytest.approx(
        locked["rolling_scores"]["tagged_fixed_visible"]["predicted"][1][-1])
    p48=load(base/"hms_vehicle_growth_observed48.json.gz")["recordings"]["20310"]["observed"][-1]
    p72=load(base/"hms_vehicle_growth_observed72.json.gz")["recordings"]["20310"]["observed"][-1]
    registered=load(base/"hms48_origin_late_frozen.json.gz")["late"]["20310"]["predictions"]["recent_rate_decline"]
    assert predict_late([view["hours"][-1],48,72],[view["counts"][-1],p48,p72])["predicted_count"]==pytest.approx(registered)


def test_public_early_model_rejects_future_or_invalid_measurements():
    from hms48_origin_predict import predict_early
    for t,c in [([2,18,25],[3,4,7]),([2,12,22],[2,-3,4]),([2,13,22],[2,np.nan,4])]:
        with pytest.raises(ValueError):
            predict_early(t,c,Path("."))
