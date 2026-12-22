from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_followup_has_four_distinct_outcomes_and_a_future_event_establishes_earlier_survival():
    from daughter_fates import outcomes
    cdk=np.ones(207)
    cdk[5*(12+2+4)]=0.
    assert outcomes(2,None,None,cdk)==[0,3,0,0]
    assert outcomes(2,9,None,cdk)==[0,0,0,1]
    assert outcomes(2,None,6,cdk)==[0,2,2,2]
    with pytest.raises(ValueError):
        outcomes(2,8,7,cdk)


def test_joint_probabilities_sum_to_one_and_event_incidence_is_monotone():
    from daughter_fates import joint
    template=dict(age=12,hour=6,active=True,cdk2=1.2,prior_cdk2=.9,apc=.4,prior_apc=.3,field="drug@6")
    donor=[{**template,"fates":x} for x in ([0,0,1,1],[0,2,2,2],[3,3,3,3])]
    pred=joint(donor,[template],"paired_velocity")[0]
    assert pred.shape==(4,4)
    assert np.allclose(pred.sum(axis=1),1)
    assert np.all(np.diff(pred[:,1:3],axis=0)>=0)


def test_fitted_forecast_accepts_delay_and_preserves_probabilities():
    from daughter_fates import forecast
    from lineage_clock import load
    folder=Path(__file__).resolve().parents[1]/"results"
    fitted=load(folder/"daughter_competing_hazards_frozen.json.gz")["fits"]
    answer=forecast({}, "MEKi",8,16,1.4,1.2,.02,.01,hazard_fits=fitted,apc_delay=1.2,estimator="hazard")
    assert answer["method"]=="hazard_lagged_phase_velocity"
    assert all(sum(p.values())==pytest.approx(1.) for p in answer["horizons"].values())
    for event in ("mitosis","g2_exit"):
        assert min(np.diff([p[event] for p in answer["horizons"].values()]))>=0
    with pytest.raises(ValueError,match="APC/C"):
        forecast({}, "MEKi",8,16,1.4,1.2,hazard_fits=fitted,apc_delay=1.2)


def test_combined_forecast_is_the_equal_weight_average_of_its_two_valid_components():
    from daughter_fates import forecast
    from lineage_clock import load
    folder=Path(__file__).resolve().parents[1]/"results"
    donor=load(folder/"daughter_fates_frozen.json.gz")
    fitted=load(folder/"daughter_competing_hazards_frozen.json.gz")["fits"]
    obs=(donor,"MEKi",8,16,1.4,1.2)
    empirical=forecast(*obs)
    projected=forecast(*obs,hazard_fits=fitted,estimator="projected")
    combined=forecast(*obs,hazard_fits=fitted)
    assert combined["method"]=="blend_velocity"
    for h,p in combined["horizons"].items():
        for label,value in p.items():
            assert value==pytest.approx((empirical["horizons"][h][label]+projected["horizons"][h][label])/2)
