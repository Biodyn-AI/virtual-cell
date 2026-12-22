"""Small direct checks for grouped support assignment and empirical quantile transfer."""
import numpy as np
import pandas as pd
from scripts import systems_growth_heterogeneity as model


def test_chain_assignment_and_never_seen():
    r = pd.DataFrame(dict(experiment=['a']*10,plate=list('aabbcdefgh'),pair=list('xyyzuabcxp')))
    folds = model.assignment(r,8)
    assert len(set(folds[:8]))==4 and (folds[:4]==folds[0]).all()
    assert folds[8]==folds[0] and folds[9]==-1
    order = [4,3,7,5,0,1,6,2,8,9]
    np.testing.assert_array_equal(model.assignment(r.iloc[order],8),folds[order])


def test_empirical_quantiles_and_signed_scale():
    source = np.array([[70.,80.,90.,60.],[70.,80.,90.,80.],[70.,80.,90.,90.]])
    q = np.array([[60.,80.,120.]])
    full,raw,rotated,uniform = model.distributions(source,q,np.array([80.]))
    # Donor -20 and +10 become -40 and +40 at the receiving profile.
    np.testing.assert_allclose(full[0,3:8],[-40.,-40.,0.,40.,40.])
    np.testing.assert_allclose(full[0,8:13],[1/3,1/3,2/3,2/3,2/3])
    np.testing.assert_allclose(raw[0,3:8],[-20.,-20.,0.,10.,10.])
    np.testing.assert_allclose(full,uniform)
    np.testing.assert_allclose(full,rotated)
    np.testing.assert_allclose(full[0,-2:],3.)


def test_exchange_and_missing_rows():
    rng = np.random.default_rng(59)
    a = rng.normal(100.,20.,size=(8,2,4))
    a[:,:,3] = [-7.,-6.]
    a[6,0,3] = -9.
    rows = pd.DataFrame(dict(pair=['1/2']*8,first=['1']*8,second=['2']*8,line=list('abcdaefg')))
    fits = np.sort(rng.normal(70.,12.,size=(8,3)),axis=1)
    y = rng.normal(60.,9.,size=5)
    b = model.block(rows,a,y,fits,np.ones(3))
    np.testing.assert_allclose(b[0,:,-1],[4.,0.,4.])
    np.testing.assert_equal(b[:,1],0.)
    assert np.max(abs(b[0]-b[2]))>0.
    rows.loc[3:5,['first','second']] = ['2','1']
    a[3:6] = a[3:6,::-1,:]
    np.testing.assert_allclose(model.block(rows,a,y,fits,np.ones(3)),b)
    for k in ('full','raw','median','rotated','uniform'):
        table = model.scaled_table(np.zeros((3,88)),b,1,k)
        np.testing.assert_array_equal(table[1,88:],0.)


def test_order_ignores_agent_orientation():
    a = np.random.default_rng(146).normal(size=(9,2,4))
    a[:3,0,1] = a[:3,1,1]
    np.testing.assert_array_equal(model.design(a),model.design(a[:,::-1]))
