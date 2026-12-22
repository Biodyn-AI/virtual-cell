"""Known-answer checks for the 891 paired contrasts."""
import numpy as np
from scripts import systems_growth_surface_contrast as c


def test_sizes():
    full = np.zeros((3,12))
    full[:,5] = [1.,0.,-50.]
    full[:,0] = [3.,-4.,-25.]
    info = c.size(full,np.zeros_like(full))
    assert info['triple_median']==1. and info['difference_median']==4.
    assert info['triple_mean']==17.


def test_pair_contrast_order():
    labels = ['direct891','direct_pair891','pair891','empty891','tree891','tree_pair891','tree_empty891']
    n = len(labels)
    sample = dict(names=np.array(labels),mae=np.arange(n,dtype=float),groups=np.array(['all']+labels),
                  omissions=['all','pair=a'],winners=np.zeros((4,1)),fixed_draws=np.tile(np.arange(n),(3,1)),
                  gains=np.tile(np.arange(n+1),(4,1)))
    stats = c.contrasts(sample)
    assert len(stats)==4 and all(z['gain']==1 for z in stats.values())


def test_selected_gain():
    z = {'groups': np.array(['all','previous_winner','expanded_winner']),
         'winners': np.zeros((4,1)), 'mae': np.array([3.,1.]),'names':np.array(['A','B']),
         'gains': np.array([[0.,2.,0.],[0.,0.,1.],[0.,3.,1.],[0.,4.,3.]]),
         'fixed_draws':np.array([[2.,1.],[3.,5.]]),'omissions':['all','day']}
    item = {'previous_winner':dict(winner='A'),'expanded_winner':dict(winner='B')}
    assert c.selected(z,item)['gain']==2.
