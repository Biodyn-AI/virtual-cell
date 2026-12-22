import numpy as np
from scripts import systems_cd4_direction_limits as d


def test_closed_triangle_interior_and_edges():
    for target,answer in [([.2,.3],[.2,.3]),([.8,.8],[.5,.5]),([-.1,.4],[0,.4]),
                          ([.6,-.2],[.6,0]),([1.2,-.4],[1,0])]:
        v = np.array(target)
        optimum,gap = d.low(v@v,-2*v,np.eye(2))
        np.testing.assert_allclose(optimum,np.sum((v-answer)**2),atol=1.e-13)
        assert gap < 1.e-13
    optimum,gap = d.low(.25,-np.ones(2),np.ones((2,2)))
    assert abs(optimum)<1.e-13 and gap<1.e-13
