"""Synthetic checks of study 565, including the two ridge fits and issue-time boundary."""
import numpy as np
import pytest
from scripts.repeat_live_burst import METHODS, features, fit, forecasts


def example():
    rng = np.random.default_rng(42)
    n = 120
    x = rng.random((2*n, 30))
    x[:, 0] = np.repeat(np.arange(24, 48, 2), 20)
    x[:, 1] = rng.uniform(2, 24, size=2*n)
    x[:, [2,3,5,6]] = rng.integers(2, size=(2*n, 4))
    x[:, 4] *= 24
    x[:, 7] *= 10
    x[:, 17:21] -= .5
    x[:, 28] = np.maximum(x[:, 23], x[:, 24])
    b = rng.uniform(.002, .44, size=2*n)
    recent = rng.uniform(0., .1, size=2*n)
    guard = rng.uniform(.002, .44, size=n)
    field = np.arange(2*n) % 4
    ix = rng.permutation(2*n)
    y = (rng.random(n) < b[:n]).astype(float)
    return x, b, recent, guard, field, ix, y


def test_history_and_acceleration():
    x = np.zeros((2,30))
    x[0,1:8] = [16,1,1,21,0,1,4]
    x[1,1:8] = [8,0,0,1,1,0,0]
    x[:,17:21] = [-.1,.2,-.4,.2]
    x[:,23:25] = [.4,.2]
    x[:,26:29] = [.8,.35,.4]
    h,d = features(x)
    np.testing.assert_allclose(h[0], [1,2/3,0,-.5,0,np.exp(-2)])
    np.testing.assert_allclose(h[1], [0,.5,0,0,1,0])
    np.testing.assert_allclose(d[0], [0,np.tanh(-.5),.2/.65,0], atol=1.e-14)
    x[:,17:21] = [.1,.1,.7,.7]
    assert (features(x)[1][:,:2] > 0).all()  # Growth slowed without reaching a new low.


def test_ridge_matches_explicit_augmented_least_squares():
    x,b,r,_,f,_,y = example()
    v = x[:,1:10]
    f[:60] = 0
    n = len(y)
    d, diagnostics = fit(v,b,r,f[:n],y,1.,True)
    mult = b*(1.-b)
    basis = mult[:,None]*np.column_stack([np.ones(len(b)),b/(.03+b),r/(.03+r)])
    a = v*mult[:,None]
    w = np.sqrt([n/4/np.sum(f[:n]==k) for k in f[:n]])
    proj = np.linalg.lstsq(np.vstack([basis[:n]*w[:,None],1.e-4*np.eye(3)]),
                           np.vstack([a[:n]*w[:,None],np.zeros((3,9))]),rcond=None)[0]
    design = a-basis@proj
    coef = np.linalg.lstsq(np.vstack([design[:n]*w[:,None],np.eye(9)]),
                           np.r_[w*(y-b[:n]),np.zeros(9)],rcond=None)[0]
    np.testing.assert_allclose(d.sum(1),design[n:]@coef,atol=1.e-11)
    assert diagnostics['stationarity'] < 1.e-9


def test_forecast_contract_and_nontrivial_updates():
    args = example()
    q,info = forecasts(*args)
    assert q.shape == (120,14) and METHODS[-1]=='burst_joint'
    assert len(set(METHODS)) == 14 and np.all((0<=q)&(q<=1))
    assert np.ptp(q[:,-1]-args[3]) > .0001
    assert len(info['joint']['coefficients']) == 34


def test_zero_and_unit_bases_produce_no_adjustment():
    x,b,r,g,f,ix,y = example()
    b[:] = np.arange(len(b))%2
    q,_ = forecasts(x,b,r,g,f,ix,y)
    np.testing.assert_array_equal(q[:,-1],g)
    np.testing.assert_array_equal(q[:,METHODS.index('burst_direct')],b[len(y):])


def test_later_frame_cannot_change_earlier_predictions_or_fit():
    args = example()
    q,info = forecasts(*args)
    x,b,r,g,_,_,_ = args
    x[-20:,1:] = 0
    b[-20:] = r[-20:] = g[-20:] = 0
    altered,check = forecasts(*args)
    np.testing.assert_allclose(q[:-20],altered[:-20],rtol=0.,atol=1.e-13)
    assert info['joint']['coefficients'] == check['joint']['coefficients']


def test_permutations_preserve_rotation_by_index():
    x,b,r,g,f,ix,y = example()
    before = forecasts(x,b,r,g,f,ix,y)[0]
    pt,ps = [np.random.default_rng(k).permutation(len(y)) for k in (42,43)]
    ids = np.r_[pt,ps+len(y)]
    after = forecasts(x[ids],b[ids],r[ids],g[ps],f[ids],ix[ids],y[pt])[0]
    np.testing.assert_allclose(before[ps],after,atol=1.e-12)


def test_refuse_new_labels_and_invalid_inputs():
    for k in (0,1,2,3,5,6):
        args = example()
        if k==0:
            args[0][-1,0] = 48
        elif k==5:
            args[5][0] = args[5][1]
        else:
            args[k][0] = np.nan
        with pytest.raises(ValueError):
            forecasts(*args)
    with pytest.raises(ValueError):
        forecasts(*args[:-1], np.zeros(121))
