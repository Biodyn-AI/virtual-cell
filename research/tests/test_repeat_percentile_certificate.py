import numpy as np
import pytest

from scripts.repeat_percentile_certificate import verify


def test_known_bound_and_wrong_claims():
    # Site one wants all weight on method 1, and site two on method 0.
    g = np.broadcast_to(np.array([np.diag([1.,0.]),np.diag([0.,1.])])[:,None], (2,6,2,2))
    info = dict(weights=np.full((6,2), .5), dual=np.array([.5,.5]),
                ratios=np.array([.25,.25]), upper=.25, lower=.25)
    for by_marker in (True,False):
        assert verify(g, np.ones(2), info, by_marker=by_marker) == pytest.approx(0.)
        for k,v in [('lower',.251),('upper',.249),('dual',np.array([.6,.4])),
                    ('weights',np.full((6,2),.49)),('ratios',np.zeros(2))]:
            with pytest.raises(ValueError):
                verify(g, np.ones(2), dict(info,**{k:v}), by_marker=by_marker)


def test_separate_feasible_space():
    g = np.broadcast_to(np.eye(2),(1,6,2,2))
    mix = np.tile([.5,.5],(6,1))
    mix[1,0] += 1e-8
    mix[1,1] -= 1e-8
    info = dict(weights=mix,dual=np.ones(1),ratios=[.5],upper=.5,lower=.5-1e-8/3)
    with pytest.raises(ValueError):
        verify(g,np.ones(1),info,by_marker=False)
    assert 0 < verify(g,np.ones(1),info,by_marker=True) < 1e-7
