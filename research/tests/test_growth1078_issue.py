import numpy as np
import torch
from scripts import growth1078_issue as fit


def test_path_derivatives_preserve_input_shape_and_nulls():
    def model(q,x,mask,mode):
        return ((x[...,6:]**2).sum(-1)*mask).sum((1,2))
    q = torch.zeros(2,16,dtype=torch.double)
    d = torch.ones(2,5,8,15,dtype=torch.double)
    e = 0.3*d[...,6:]
    ok = torch.zeros(2,5,8,dtype=torch.bool)
    ok[1,2,3] = True
    stats = fit.path([model],q,d,e,ok)
    # F = 90*(.3+.7t)^2
    np.testing.assert_allclose(stats,[[0]*4,[8.1,90.,37.8,126.]],atol=1.e-12)


def test_features_do_not_fill_missing_neighbors_with_final_record():
    rng = np.random.default_rng(42)
    query = rng.normal(size=(3,16))
    donor = rng.normal(size=(12,15))
    ids = np.full((3,5,8),-1)
    ids[1,0,0] = 4
    pred = np.zeros((12,9))
    x = fit.features(query,donor,ids,pred,np.zeros((3,9)))
    donor[-1,:] = 20.
    np.testing.assert_array_equal(x,fit.features(query,donor,ids,pred,np.zeros((3,9))))
    assert x.shape==(3,50)
    assert (x[0,25:]==0).all()
    np.testing.assert_allclose(x[1,25:30],[1,donor[4,10],0,donor[4,6:].mean(),donor[4,6:].mean()])


def test_ridge_matches_direct_robust_normal_equations():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(300,7))
    x = fit.expand(z)
    y = 24*rng.normal(size=300)
    w = rng.uniform(.1,2.,size=len(y))
    trajectory = fit.solve(x,y,w,7)
    t = y.clip(-20,20)
    v = w
    for b in trajectory:
        penalty = np.diag([50]+[500]*7+[5000]*28)
        expected = np.linalg.solve((x.T*v)@x+penalty,x.T@(v*t))
        np.testing.assert_allclose(b,expected,rtol=0.,atol=1.e-12)
        v = w*6./np.maximum(6.,abs(x@expected-t))
    assert trajectory.shape==(4,36)


def test_direct_forecast_is_blended_after_adding_exact_reference():
    paths = np.array([[[0.,0.,1.,3.]]]*4)
    values = fit.assemble(np.array([9.]),paths,np.array([12.]),np.array([4.]),np.array([1.]))
    assert values.shape==(1,14)
    np.testing.assert_allclose(values[0],[11.5,11.5,12.,11.5,10.25,12.75,10.,12.,4.,1.,10.75,10.45,9.,11.5])
