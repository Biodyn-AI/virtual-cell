from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_confirmation_requires_prior_low_and_five_consecutive_visible_highs():
    from apc_reactivation_forecast import first_reactivation
    a=np.full(100,.5)
    a[45:48]=.1
    a[62:65]=.9
    a[66:71]=.8
    low,react=first_reactivation(a,0,None,.2,.8)
    assert low==47 and react==70
    assert first_reactivation(a,0,2.,.2,.8)==(47,None)
    assert first_reactivation(a,48,None,.2,.8)==(None,None)


def test_observed_apc_preserves_true_zero_and_requires_current_visibility():
    from apc_reactivation_forecast import observed_apc
    a=np.zeros(76);c=np.ones(76)
    c[67]=0
    obs=observed_apc(c,a,61)
    assert np.isnan(obs[:63]).all()
    assert obs[66]==0 and np.isnan(obs[67]) and obs[68]==0


def test_drop_confirmation_and_reactivation_use_matching_clocks_and_masks():
    from apc_reactivation_forecast import drop_confirmation
    smooth=np.full(90,1.)
    smooth[63:]=.4
    raw=np.ones(90);raw[65]=0
    assert drop_confirmation(smooth,raw,0,None)==70
    assert drop_confirmation(smooth,raw,0,2.) is None


def test_cascade_features_ignore_future_and_use_only_confirmed_landmarks():
    from apc_reactivation_forecast import cascade_features
    level=np.zeros(100)
    level[68:81]=np.linspace(.1,.7,13)
    before=cascade_features(level,60,78,80,.8)
    level[79:]=1.
    assert cascade_features(level,60,78,None,.8)==pytest.approx(before)
    assert before[0]==0 and before[1]==0
    confirmed=cascade_features(level,60,78,72,.8)
    assert confirmed[0]==1 and confirmed[1]==pytest.approx(1.2)


def test_forecast_from_prefix_must_be_observable_and_accepts_no_future_frames():
    from predict_apc_reactivation import forecast
    from apc_reactivation_forecast import MODELS,features
    from cdk2_exit_source import timed_rows
    hour=8.6;birth=-4.;n=round(5*(12+hour))+1
    doc={"dhb":[.8]*n,"apc":[.05]*n,"no_recorded_fate":True}
    raw=np.asarray(doc["dhb"]+[np.nan]*30);apc=np.asarray(doc["apc"]+[np.nan]*30)
    row=timed_rows("MEKi","test",birth,None,None,raw,apc,[hour])[0]
    row.update(present=[0]*7,lagged=[0]*7)
    beta={m:[0.]*features([row],m,True).shape[1] for m in MODELS}
    fits={"primary":{"MEKi":{"mixed":True,"beta":beta,"bins":np.full((4,9,5),.2).tolist()}}}
    assert forecast(fits,"primary","MEKi",hour,birth,doc)["probabilities"]["cdk_drop"]==.5
    with pytest.raises(ValueError,match="prefix"):
        forecast(fits,"primary","MEKi",hour,birth,{**doc,"apc":doc["apc"]+[.5]})
    with pytest.raises(ValueError,match="previous"):
        forecast(fits,"primary","MEKi",hour,birth,{**doc,"no_recorded_fate":False})
    doc["apc"][-12:]=[1.]*12
    with pytest.raises(ValueError,match="reactivation"):
        forecast(fits,"primary","MEKi",hour,birth,doc)


def test_binned_reporter_forecasts_interpolate_only_past_training_summaries():
    from apc_reactivation_forecast import bin_predictions
    grid=np.zeros((4,9,5))
    grid[0,:,:]=.1;grid[1,:,:]=.5
    row={"hour":3.,"present":[0.,0.,.2,.6,0.,.54,0.]}
    assert bin_predictions([row],grid)[0]==pytest.approx(.3)
