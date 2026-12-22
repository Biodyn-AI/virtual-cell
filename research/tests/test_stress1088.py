import numpy as np
from scripts.stress1088 import cross_losses, retrieval, mixture_grid


def test_masked_mse_matches_individual_means():
    p=np.array([[[1.,2],[3,4]],[[0.,1.],[2,1.]]])
    y=np.array([[np.nan,1],[0.,3.]])
    z=cross_losses(p,y)
    np.testing.assert_allclose(z[:,0,0],[1.,5.])
    np.testing.assert_allclose(z[:,1,1],[0.,4.])
    w=np.array([.3,.7])
    np.testing.assert_allclose(w@z@w,np.nanmean((np.einsum('k,knm->nm',w,p)-y)**2,axis=1))


def test_grid_excludes_nominee():
    names,w=mixture_grid(['a','b','trial'],'trial')
    assert len(names)==11 and np.all(w[:,2]==0)
    np.testing.assert_allclose(w.sum(1),1.)


def test_offset_removal():
    y=np.eye(5)
    assert retrieval(y,y+np.arange(5),True)==1.
    assert retrieval(y,np.ones_like(y),True)==.2
