import numpy as np
from scripts import systems_protein_transplant as m


def test_retain_only_concordant_effects():
    a = np.array([-.3,.2,-.4,.1,.1,.0])
    b = np.array([-.2,.3,.2,-.4,0.,.2])
    expected = [-.2,.2,0.,0.,0.,0.]
    np.testing.assert_array_equal(m.agreement(a,b),expected)
    np.testing.assert_array_equal(m.agreement(b,a),expected)


def test_quarter_step_and_zero_control():
    rng = np.random.default_rng(16)
    a = rng.uniform(-.02,.02,(20,6))
    a -= a.mean(0)
    anchor = np.full(a.shape,.5)
    first,second = np.full((9,20,6),.5),np.full((8,20,6),.5)
    first[-1] += 2*a
    second[-1] += a
    x = m.estimate(anchor,first,second)
    np.testing.assert_allclose(x[0],anchor+.25*a)
    np.testing.assert_allclose(x[1],anchor+a)
    np.testing.assert_allclose(x[2],anchor-.25*a)
    np.testing.assert_allclose(x[6],anchor)
    np.testing.assert_array_equal(x[8:],second)
    np.testing.assert_allclose(x.mean(axis=1),.5)
    second[-1] -= 2*a
    np.testing.assert_allclose(m.estimate(anchor,first,second)[0],anchor)


def test_reselect_on_the_full_competition():
    base = list(m.prior.PUBLIC)+list(m.prior.CONVENTIONAL)
    methods = base+[str(i) for i in range(len(base),277)]+m.NAMES
    names,design,group = m.fields(methods)
    assert len(names)==293+293*292*3//2
    assert len(group['previous'])==114955 and len(group['public'])==590
    assert len(group['full'])==len(names)-1
    assert not np.any(design[group['eligible'],:2]==277)
