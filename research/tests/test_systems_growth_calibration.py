"""Study 992. Synthetic numerical and information-boundary checks."""
import numpy as np
import pandas as pd
import pytest
from test_systems_growth_edges import labels
from scripts import systems_growth_calibration as m
from scripts import systems_growth_calibration_score as score


def earlier():
    source = m.prior.src.prior.src
    old = source.prior.src
    return labels()+old.primary.NAMES+old.prior.src.NAMES+old.NAMES+source.NAMES+m.prior.src.NAMES


def synthetic():
    rng = np.random.default_rng(42)
    p = rng.normal(70.,11.,(68,10))
    z = m.features(p,rng.normal(90.,30.,(68,2)),np.arange(68))
    y = rng.normal(68.,13.,68)
    return p,z,y,np.full(68,1/68)


def test_no_query_communication_or_out_of_range_inputs():
    p,z,_,_ = synthetic()
    np.testing.assert_array_equal(z[:,0],1.)
    assert z.shape==(len(p),6) and z.min()==0. and z.max()==1.
    np.testing.assert_allclose(m.features(p[:1],np.array([[120.,85.]]),np.array([30.])),
        [[1.,.3,1.,.5,min(abs(p[0,0]-p[0,1])/10,1.),min(np.ptp(p[0,4:7])/10,1.)]])


def test_direct_classification_loss_and_derivative():
    p,z,y,w = synthetic()
    p,z = p[:,:3],z[:,:2]
    y[0] = np.median(p[0])
    theta = np.arange(8)/8.
    loss = m.objective(p,z,y,w,False)
    value,g = loss(theta)
    reference = .001*(theta@theta)
    for votes,switch,target,weight in zip(p,z,y,w,strict=True):
        intercept,*slopes = switch@theta.reshape(2,-1)
        for t in np.median(votes)+np.array([-20.,-10.,-4.,0.,4.,10.,20.]):
            logits = .01*(np.median(votes)-t)+intercept+slopes@np.arcsinh((votes-t)/10.)
            reference += weight/7.*np.logaddexp(0.,-logits if target>t else logits)
    assert abs(value-reference)<1.e-12
    h = np.eye(len(g))*1.e-5
    np.testing.assert_allclose(g,[(loss(theta+e)[0]-loss(theta-e)[0])/2.e-5 for e in h],atol=1.e-8)


@pytest.mark.parametrize('linear',[True,False])
def test_root_symmetric_and_monotonic(linear):
    p = np.array([[60.,70.,80.],[0.,0.,0.]])
    z = np.eye(2)
    beta = np.array([[0.,1.,3.,1.],[.25,0.,0.,0.]])
    np.testing.assert_allclose(m.median(p,z,beta,linear),[70.,25.],atol=1.e-9)
    with pytest.raises(AssertionError):
        m.median(p,z,-beta,linear)


def test_constrained_optimum_and_both_boundary_orders():
    p,z,y,w = synthetic()
    beta,info = m.fit(p,z,y,w,False)
    assert info['stationarity']<1.e-5 and (beta[:,1:]>=0).all()
    np.testing.assert_array_equal(m.project([2.,10.,4.,8.],[1.,8.,0.,6.],[3.,5.,4.,6.]),[2.,8.,4.,6.])


def test_pair_and_plate_exclusion():
    frame = pd.DataFrame(dict(pair=list('abcd'),site=['s']*4,experiment=['e']*4,plate=list('jkjl')))
    m.check_folds(frame,[(np.array([1,3]),np.array([0,2])),(np.array([0,2]),np.array([1,3]))])
    with pytest.raises(AssertionError):
        m.check_folds(frame,[(np.array([0,1,3]),np.array([2])),(np.array([2]),np.array([0,1,3]))])


def test_registry():
    prev = earlier()
    names,index,groups = m.prior.field(prev)
    new,pairs,contest = score.field(prev+m.NAMES)
    assert names==new[:len(names)] and len(names)==82132 and len(new)==86227
    assert new[-1]=='calibration992' and not (pairs[:-1]==len(prev)+9).any()
    np.testing.assert_array_equal(index,pairs[:len(index)])
    for k,g in groups.items():
        np.testing.assert_array_equal(contest['988_'+k],g)
    assert len(contest)==58
    assert [len(contest[k]) for k in ('all','singles','controls','matched','new_matched')]==[86226,414,45,2080,45]
