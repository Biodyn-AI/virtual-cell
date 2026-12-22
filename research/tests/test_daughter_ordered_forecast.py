from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_temporal_projection_conserves_mass_and_improves_distance_to_observed_histories():
    from daughter_ordered_forecast import ordered
    probabilities=np.array([[[.2,.7,.05,.05],[.6,.05,.3,.05],[.1,.5,.01,.39],[.2,.2,.2,.4]]])
    fixed=ordered(probabilities)
    assert np.allclose(fixed.sum(2),1) and fixed.min()>=-1e-10
    assert np.diff(fixed[:,:,1:3],axis=1).min()>=-1e-10
    for labels in ([0,1,1,1],[0,3,0,2],[2,2,2,2],[3,0,3,0]):
        truth=np.eye(4)[labels]
        assert np.square(fixed-truth).sum()<=np.square(probabilities-truth).sum()+1e-10
    assert ordered(fixed)==pytest.approx(fixed,abs=1e-10)


def test_projection_of_two_reversed_division_probabilities_has_exact_solution():
    from daughter_ordered_forecast import ordered
    # The other three components absorb the isotonic correction equally.
    p=np.array([[[.1,.7,.1,.1],[.3,.1,.3,.3],[.02,.72,.24,.02],[.01,.74,.24,.01]]])
    q=ordered(p)
    assert q[0,:2,1]==pytest.approx([.4,.4])
    assert q[0,:2]==pytest.approx(np.array([[.2,.4,.2,.2],[.2,.4,.2,.2]]),abs=1e-8)
