"""897. Direct leave-one-line regressions and profile alignment checks."""
import numpy as np
import pandas as pd
from scripts import systems_growth_susceptibility as model


def test_local_regression_against_augmented_lstsq():
    rng = np.random.default_rng(42)
    x = rng.uniform(70,110,(17,6))
    q = rng.uniform(75,115,(3,6))
    growth = x[:,1]+x[:,4]-90+rng.normal(0,4,len(x))
    measured,rotated = model.local(x,growth,q,np.zeros(3))
    assert np.max(abs(measured-rotated))>1.
    center = np.median(x,axis=0)
    scale = np.maximum(10,1.4826*np.median(abs(x-center),axis=0))
    z = np.column_stack([np.ones(len(x)),(x-center)/scale])
    for i,query in enumerate(q):
        v = np.r_[1.,(query-center)/scale]
        d = np.linalg.norm(z-v,axis=1)
        w = 1/(1+d**2/6)
        mean = np.average(growth,weights=w)
        def fit(keep):
            weights = np.sqrt(w[keep])
            X = np.vstack([weights[:,None]*z[keep],np.sqrt(8)*np.eye(7)[1:]])
            t = np.r_[weights*growth[keep],np.zeros(6)]
            return np.linalg.lstsq(X,t,rcond=None)[0]
        np.testing.assert_allclose(measured[i,0],mean)
        np.testing.assert_allclose(measured[i,3],v@fit(slice(None))-mean)
        errors = [growth[j]-z[j]@fit(np.arange(len(z))!=j) for j in range(len(x))]
        np.testing.assert_allclose(measured[i,9],np.sqrt(np.mean(np.square(errors))))


def test_exchange_repeats_and_missing_support():
    rng = np.random.default_rng(125)
    rows = pd.DataFrame(dict(first=['2']*7,second=['1']*7,line=list('abcdefg')))
    raw = rng.normal(100,5,(7,2,4))
    raw[:,:,3] = [-7.,-6.]
    raw[-1,0,3] = -3.
    y = np.arange(5)*6+60.
    start = np.array([70.,85.])
    baseline = model.block(rows,raw,y,start)
    reverse = rows.copy()
    reverse.loc[[1,5],['first','second']] = ['1','2']
    swapped = raw.copy()
    swapped[[1,5]] = swapped[[1,5],::-1,:]
    np.testing.assert_allclose(model.block(reverse,swapped,y,start),baseline)
    pos = [0,1,1,2,3,4,5,6]
    np.testing.assert_allclose(model.block(rows.iloc[pos],raw[pos],y[pos[:6]],start),baseline)
    np.testing.assert_array_equal(baseline[:,1],0.)
    np.testing.assert_array_equal(baseline[:,0,18],5.)
    np.testing.assert_array_equal(baseline[0,0,15],baseline[1,0,15])
    np.testing.assert_allclose(baseline[2,0,15],5.)


def test_roles_and_ablation():
    x = np.array([[0,40,0,0,60,0],[0,150,0,0,80,0],[0,-30,0,0,-10,0]])
    np.testing.assert_allclose(model.offset(x),[[0,24,40],[0,80,80],[0,-30,-30]])
    block = np.ones((3,4,20))
    assert not model.variant(block,'location')[:,[3,4,5,9,10,11,12,13,14,16]].any()
    assert not model.variant(block,'no_noise')[:,6:].any()
    np.testing.assert_equal(block,1.)


def test_no_local_contribution_without_three_distinct_donors():
    rng = np.random.default_rng(550)
    x = rng.normal(size=(8,88))
    bank = rng.uniform(20.,50.,size=(3,8,20))
    bank[:,5,:] = 0.
    bank[:,7,:] = 0.
    for name in ('location','no_noise','uniform','rotated','full'):
        table = model.scaled_table(x,bank,6,name)
        np.testing.assert_array_equal(table[[5,7],88:],0.)
        np.testing.assert_array_equal(table[[2,6],-1],1.)
