import numpy as np
from scripts import systems_matched_forty as m


def test_sign_integration_and_floor_for_arbitrary_observations():
    rng = np.random.default_rng(998)
    a,b,u,v = rng.normal(size=(4,100))
    a[:5] = b[:5]
    y = m.terms(a,b,u,v)
    np.testing.assert_allclose(m.integral(a,b,u),abs(a-u)-abs(b-u),atol=1.e-14)
    np.testing.assert_allclose(y['floor'],.5*abs(u-v))
    np.testing.assert_allclose(y['floor'],.5*(abs((u+v)/2-u)+abs((u+v)/2-v)))
    assert np.all(.5*(abs(b-u)+abs(b-v))>=y['floor']-1.e-14)
    assert np.all(abs(y['gain_K'])<=abs(b-a)+1.e-14)


def test_directions_and_ratio_of_sums():
    a,b = np.zeros(5),np.array([2.,1.,1.,0.,1.])
    y = m.terms(a,b,np.array([2.,0.,1.,4.,.5]),np.array([2.,0.,0.,6.,1.]))
    weights = np.array([[1.,1.],[2.,0.],[0.,2.]])
    report = m.aggregate(y,np.array([0,0,1,1,1]),weights)
    np.testing.assert_allclose(report['weighted_both'],[.4,2/3,0.])
    np.testing.assert_allclose(report['opposite'],[.2,0.,1/3])
    np.testing.assert_allclose(report['neutral'],[.4,0.,2/3])
    np.testing.assert_allclose(report['weighted_neutral'],[.2,0.,.5])


def test_pairing_keeps_shared_finite_genes_without_requiring_other_clocks():
    values = np.array([[1.,2.,3.,4.],[5.,6.,7.,8.]])
    ids = np.array(['B','D','C','A'])
    sources = [(np.array(['A','C','B','D']),np.array([10.,np.nan,20.,30.])),
               (np.array(['D','E','A','C']),np.array([40.,50.,60.,70.]))]
    k,x = m.match(ids,values,sources)
    np.testing.assert_equal(k,[1,3])
    np.testing.assert_equal(x,[[2.,4.],[6.,8.],[30.,10.],[40.,60.]])
