from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_two_window_calculation_cannot_read_later_frames():
    from history_counts import history_pair
    trace=np.ones((60,13));trace[:,12]=np.arange(1,61)
    observed=history_pair(trace,35)
    trace[36:,12]=1e8
    assert history_pair(trace,35)==observed
    assert observed==pytest.approx((34.,19.))


def test_held_labels_are_absent_from_probs_and_same_features_retain_ids():
    from history_counts import get_predictions
    from daughter_reporter_history import fit
    peers=[dict(id=i,field="donor",age=6+i%25,hour=0,active=False,cdk2=.1+(i%16)/8,prior_cdk2=.3+i%5/3,y=i%3==0) for i in range(75)]
    fitted=fit(peers,("age","level","velocity"),False)
    target=[dict(peers[1],y=True),dict(peers[2],y=True)]
    pred=get_predictions(target,fitted)
    for r in target:r["y"]=False
    assert get_predictions(target,fitted)==pred
