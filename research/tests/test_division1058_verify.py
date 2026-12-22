import numpy as np
from scripts import division1058 as m
from scripts import division1058_verify as audit


def test_recompute_pair_weights_by_another_route():
    rng = np.random.default_rng(1284)
    a = rng.uniform(.1,2,(30,4))
    b = rng.uniform(.1,2,(21,4))
    i,j = np.array([3,5,7]),np.array([9,17,1])
    for mode in ('joint','independent','eligible','position'):
        expected = m.links(a,b,i,j,mode)
        np.testing.assert_allclose(audit.match(a,b,i,j,mode),expected,atol=2.e-13)


def test_literal_traversal_includes_left_on_threshold():
    params = dict(splits=np.array([[0,1.,1,2,0,0],[0,0,0,0,1,.4],[0,0,0,0,1,.2],
                                   [0,0,0,0,1,-.1]]),lengths=[3,1],root=np.array([[.25]]))
    np.testing.assert_allclose(audit.forest(np.array([[.5],[1.],[2.]]),params),[.55,.55,.35])
