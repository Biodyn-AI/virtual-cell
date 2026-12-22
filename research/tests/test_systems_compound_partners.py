import numpy as np
from scripts import systems_compound_partners as m


def test_block_regression_matches_direct_gaussian_conditioning():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(6,3))
    kernel = X@X.T+np.eye(6)
    H = rng.normal(size=(6,4,3))
    response = rng.normal(size=(6,4))
    train = np.array([0,2,4,5])
    query = np.array([1,3])
    actual = m.conditional(kernel,H,train,query,response)
    dense = np.kron(kernel,np.eye(4))+H.reshape(24,3)@H.reshape(24,3).T
    block = np.arange(24).reshape(6,4)
    t = block[train].ravel()
    q = block[query].ravel()
    expected = dense[np.ix_(q,t)]@np.linalg.solve(dense[np.ix_(t,t)],response[train].ravel())
    np.testing.assert_allclose(actual.ravel(),expected,atol=1.e-12)


def test_labeled_partner_contrasts_and_reference_correlation():
    z = np.array([[0.,0.,1.],[1.,0.,0.],[0.,0.,1.]])
    close,contrasts = m.geometry([z],2)
    assert close[0,2]==1 and close[0,1]<.01
    np.testing.assert_allclose(contrasts.sum(1),0.,atol=1.e-12)
    np.testing.assert_equal(contrasts[1],0.)
    assert contrasts[0,1,0]>0
    assert m.geometry([z],3)[1].shape==(3,3,0)


def test_exclude_every_tumor_of_one_person_and_do_not_use_missing_mass():
    generator = np.random.default_rng(42)
    d = np.array([3,5,5,6,6])
    values = [generator.dirichlet(np.ones(c),size=8) for c in (4,4,5)]
    first,_ = m.predict(d,values,1)
    values[1][d.tolist().index(5):3] = 0.
    second,_ = m.predict(d,values,1)
    np.testing.assert_allclose(first[d==5],second[d==5],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(second.sum(2),1.)
    assert (second>=0).all()


def test_reference_target_and_unequal_tumor_counts():
    d = np.array([0,1,1,2])
    z = np.tile([0.,.5,.5],(7,1))
    v = [z.copy(),z.copy()]
    a,_ = m.predict(d,v,0)
    v[0][4] = [0.,1.,0.]
    b,_ = m.predict(d,v,0)
    assert abs(a[0,-1,0]-b[0,-1,0])>.01
    np.testing.assert_allclose(a[:,m.MODES.index('tumors')],b[:,m.MODES.index('tumors')])
