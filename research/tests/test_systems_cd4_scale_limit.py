import numpy as np
import pytest
from scripts import systems_cd4_scale_limit as m


def test_vertex_interior_edge_and_singular_solution():
    for values,minimum in [
        ([[1],[2],[3]],1.),([[1],[1],[1]],1.),
        ([[2],[0],[-1]],0.),([[1,0],[0,1],[1,1]],.5),
        (np.eye(3),1/3)
    ]:
        x = np.asarray(values,dtype=float)
        q = x@x.T
        w,lower,loss = m.best(q)
        assert np.min(w)>=0 and w.sum()==pytest.approx(1.)
        assert lower<=minimum+1.e-12 and loss==pytest.approx(minimum)
        m.check(q,w,lower,loss)


def test_cannot_pass_with_an_incorrect_or_nonconvex_solution():
    with pytest.raises(ValueError):
        m.check(np.eye(3),np.array([.5,.5,0.]),.5,.5)
    with pytest.raises(ValueError):
        m.check(np.diag([-1.,1.]),np.array([1.,0.]),-1.,-1.)


def test_exact_reselection_changes_with_the_resampled_participants():
    rivals = np.array([[.4,.8],[.9,.2]])
    bounds = np.array([[.10,.11],[.20,.12]])
    rows = m.comparisons(rivals,bounds,0,(41,))
    assert rows[0]['gain']==pytest.approx(.35)
    np.testing.assert_allclose(rows[1]['omissions'],[40.,72.5])
    draws = np.random.default_rng([866,0,41]).multinomial(2,[.5,.5],41)/2.
    means = (draws@rivals).min(axis=1)
    expected = 100.*(means-draws@bounds[:,0])/means
    np.testing.assert_allclose(rows[0]['percent_limits']['41']['family'],np.quantile(expected,[1/240,239/240]))
