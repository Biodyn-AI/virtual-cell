import numpy as np
from repeat_p27_independent_forecast import single_map


def test_reversal_changes_only_kinetic_component_of_matched_blend():
    rng=np.random.default_rng(16);x=rng.random((64,3));q=rng.random((12,3));y=rng.random(64)
    t=np.repeat(['a','b'],32);h=np.repeat(['a','b'],6)
    xt=np.linspace(0,1,80);extra=rng.random(12)
    model=single_map(x,y,q,t,h,xt,xt**2,extra,[8.,7.,4.])
    rev=single_map(x,y,q,t,h,xt[::-1],xt**2,extra,[8.,7.,4.])
    for key in ('raw','pooled','local','both'):
        np.testing.assert_allclose(2*model[key+'_blend']-model[key],extra)
    assert np.abs(model['raw']-rev['raw']).max()>.1
