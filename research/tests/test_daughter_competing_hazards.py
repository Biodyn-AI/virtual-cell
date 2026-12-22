from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_conditional_fates_are_conserved_and_unresolved_tracks_can_return():
    from daughter_competing_hazards import accumulate
    h=np.array([[[.5,.3,.2],[.8,.1,.1],[1,0,0],[1,0,0]]])
    out=accumulate(h,np.array([[.4,.1,0.,0.]]))[0]
    assert out.sum(axis=1)==pytest.approx([1.]*4)
    assert out[:2]==pytest.approx(np.array([[.3,.3,.2,.2],[.36,.35,.25,.04]]))
    assert out[-1]==pytest.approx([.4,.35,.25,0.])


def test_softmax_estimates_the_class_frequencies_with_intercept_only():
    from daughter_competing_hazards import softmax_fit, predict_softmax
    x=np.ones((20,1)); y=np.array([0]*12+[1]*5+[2]*3)
    params=softmax_fit(x,y,np.ones(len(y)),3)
    assert predict_softmax(x[:1],params)[0]==pytest.approx([.6,.25,.15],abs=1e-5)
