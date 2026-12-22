import numpy as np
from scripts import growth1087_score as score


def test_purged_and_previous_six_input_contests_are_distinct():
    p = np.arange(30,dtype=float).reshape(3,10)
    history = np.arange(33,dtype=float).reshape(3,11)
    labels,values = score.bank(p,history)
    assert len(labels)==57==len(set(labels))
    np.testing.assert_array_equal(values[:,9],p[:,:2].mean(1))
    np.testing.assert_array_equal(values[:,44],p[:,7:9].mean(1))
    np.testing.assert_array_equal(values[:,45:54],history[:,2:])
    np.testing.assert_array_equal(values[:,54:56],history[:,:2])
    np.testing.assert_array_equal(values[:,-1],p[:,9])
    z = np.full((2,57),3.)
    z[:,45:54] = [[2.],[5.]]
    z[:,54] = [1.,2.]
    z[:,55] = [.5,4.]
    past = np.array([[.9,1.1],[2.5,2.7]])
    chosen = score.targets(z,past)
    np.testing.assert_allclose(chosen,[[3.,2.,2.,.9,1.,.5],[3.,3.,5.,2.,2.,2.]])


def test_one_failed_site_precludes_a_win():
    groups = {k:{'negative':0,'ci':{'0.975':[.01,.1]}} for k in ('purged','six','all')}
    panels = {site+'_date':dict(groups=dict(groups)) for site in ('FF','FG')}
    assert score.decision(panels)==[True,True,True]
    panels['FG_date']['groups']['six'] = dict(negative=1,ci={'0.975':[.01,.1]})
    assert score.decision(panels)==[True,False,False]
