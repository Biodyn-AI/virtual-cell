import numpy as np
from scripts import early1050_score as assess
from vhcell.systems_field import build_field


def test_competition_excludes_nominee_and_duplicates():
    old = ['zero','1022.coupled','other']
    labels,spec = build_field(old)
    names,extra,groups = assess.competition(old,[True,True,False])
    assert len(names)==len(set(names))==len(labels)+9+132
    assert len(extra)==143 and len(groups['same_prior'])==140
    assert len(groups['prior_direct'])==5
    assert len(groups['combined'])==145
    assert len(groups['wider'])==len(names)-1
    assert all(0 not in ids for ids in groups.values())
    assert all('1050.erk' not in k for k in names[1:])
    assert all('other' not in names[i] for i in groups['combined'])


def test_control_mixture_precedes_absolute_loss():
    small = np.zeros((9,2,2))
    small[1,0,0] = 2.
    small[2,0,0] = -2.
    parent = np.array([[.2,.3,.4,.5],[.6,.8,.7,.9]])
    x = assess.reconstruct(np.array([1,3]),np.array([1,2]),np.array([0,1]),parent,small)
    assert x.shape==(11,2) and x[1,0]==2 and x[2,0]==-2
    assert x[-1,1]==.7 and x[0,1]==.7 and x[8,1]==0. and x[9,1]==0.
    stats = assess.measure(x,[0,1],np.array([0.,.9]),2,[(1,2,.5),(1,1,1.)])
    np.testing.assert_allclose(stats,[[0.,2.],[.2,.2]])


def test_fixed_winner_rows_are_preserved_once():
    names,_,groups = assess.competition(['zero','1022.coupled','other'],[True,True,False])
    values = np.ones((1,6,len(names)))
    values[:,:,names.index('other')] = .1
    counts = np.ones((1,6))
    rows = assess.compare(values,counts,names,9,{assess.NOMINEE:groups},50,637)[assess.NOMINEE]
    assert len(rows)>14
    assess.validate_rows(rows,groups)
    assert sum(row['comparison']=='other' for row in rows)==1
