import numpy as np
import pandas as pd
import torch
from scripts import growth1087 as fit


def test_purge_entire_plate_and_query_pairs_across_sites():
    r = pd.DataFrame(dict(site=['A']*6,experiment=[1]*6,plate=[0,0,1,1,2,2],
                          pair=list('UVWXYZ'),newplate=[0,0,0,0,1,1]))
    assert fit.include(r,{'U','Z'}).tolist()==[False,False,True,True,False,False]


def test_folds_keep_transitive_pair_plate_components_intact():
    r = pd.DataFrame(dict(site=['A']*8,experiment=[1]*8,plate=[0,0,1,1,2,3,4,4],
                          pair=list('ABBCDEFG')))
    fold,group = fit.partition(r)
    assert len(set(fold))==3 and len(set(group))==4
    assert len(set(fold[:4]))==1 and fold[6]==fold[7]


def test_no_agent_orientation_or_extrapolation():
    x = np.array([[60.,90.,10.,15.,-13.,3.],[100.,110.,99.,100.,80.,-9.]])
    u = fit.features(x)
    np.testing.assert_array_equal(u,fit.features(x[:,[3,4,5,0,1,2]]))
    np.testing.assert_allclose(u[:,6:], [[-13.,-13.],[80.,80.]])


def test_distribution_loss_and_median_boundaries():
    y = torch.tensor([-150.,-80.,50.,260.])
    cdf = fit.target(y)
    assert cdf.shape==(4,120)
    assert torch.all(cdf[:,1:]>=cdf[:,:-1])
    p = torch.diff(torch.nn.functional.pad(cdf,(1,1),value=0.),dim=1)
    p[:,-1] += 1
    np.testing.assert_allclose(fit.median(p),[-100.,-80.,50.,200.])


def test_convex_weights_can_exclude_ordinal_and_one_source_is_not_duplicated():
    x = np.array([[0.,3.,5.],[0.,-4.,-3.]])
    w = fit.stack(x,np.zeros(2),np.full(2,.5))
    assert w[0]>.99 and abs(w.sum()-1)<1.e-9
    frame = pd.DataFrame(dict(site=['A','A','A','B'],pair=list('XXYZ')))
    np.testing.assert_allclose(fit.balance(frame),[.125,.125,.25,.5])
