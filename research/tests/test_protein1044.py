import numpy as np
from scipy.stats import rankdata
import torch

from scripts import protein1044 as m


def test_scale_preserves_rank_ties_and_per_marker_flags():
    rng = np.random.default_rng(128)
    x = rng.integers(0,12,(3,128,11))
    x[:,:,1] = 0
    templates = rng.lognormal(2,2,(9,11))
    multipliers = m.factors(x,templates)
    assert multipliers.shape==(13,11) and multipliers.min()>=1/128 and multipliers.max()<=128
    np.testing.assert_array_equal(multipliers[0],1.)
    np.testing.assert_array_equal(multipliers[11,:5],multipliers[10,:5])
    np.testing.assert_array_equal(multipliers[12,5:],multipliers[10,5:])
    np.testing.assert_array_equal(multipliers[11,5:],1.)
    np.testing.assert_array_equal(multipliers[12,:5],1.)
    for w in multipliers:
        np.testing.assert_array_equal(rankdata(x*w,axis=1),rankdata(x,axis=1))
        np.testing.assert_array_equal(x*w==0,x==0)


def test_fold_isolation_and_panel_lengths():
    rng = np.random.default_rng(40)
    ref = rng.integers(0,24,(2,128,11))
    templates = rng.uniform(.3,5,(9,11))
    torch.manual_seed(7)
    model = m.issue.net.Network('joint').eval()
    a = m.masked([model],ref,templates,0)
    ref[:,:32,5:] = 150
    b = m.masked([model],ref,templates,0)
    np.testing.assert_array_equal(a,b)
    assert a.shape==(10,2,32,6)
    np.testing.assert_allclose(a.mean(2),.5,atol=1.e-12)
    queries = [ref[0,:20,:5],ref[1,:13,:5]]
    out = m.predict([model],ref,queries,np.ones(11))
    assert out.shape==(33,6)
    np.testing.assert_allclose(out[:20].mean(0),.5,atol=1.e-12)


def test_weights_and_mixtures():
    rng = np.random.default_rng(5)
    loss = rng.uniform(.054,.055,(4,10,5,6))
    w = m.weights(loss)
    x = np.exp(-loss.mean((0,2))/.0005)
    np.testing.assert_allclose(w,x/x.sum(0),atol=1.e-12)
    p = rng.random((13,57,6))
    pred = m.combine(p,w)
    assert pred.shape==(7,57,6)
    for k in range(6):
        np.testing.assert_allclose(pred[0,:,k],w[:,k]@p[:10,:,k])
        np.testing.assert_allclose(pred[6,:,k],np.r_[w[0,k],w[:0:-1,k]]@p[:10,:,k])
