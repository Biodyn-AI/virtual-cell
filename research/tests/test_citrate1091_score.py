import numpy as np
from scripts import citrate1091_score as s


def test_reselect_on_each_draw_must_not_use_the_fixed_winner():
    loss=np.array([[0.,2.,.8],[3.,0.,.9]])
    weights=np.array([[.5,.5],[1.,0.],[0.,1.]])
    groups={'field':[0,1],'one':[0],'all':[0,1,2]}
    scores=s.minima(loss,weights,groups)
    np.testing.assert_allclose(scores['field'],[1.,0.,0.])
    np.testing.assert_allclose(scores['one'],[1.5,0.,3.])
    np.testing.assert_allclose(scores['all'],[.85,0.,0.])


def test_group_counts_and_history_exclude_nominee_pairs():
    names=[f'earlier_{i}' for i in range(44)]+['dilution1080']+s.m.NAMES
    terms,_,ix=s.extend(np.arange(2),[],names,np.zeros((2,len(names),6)))
    g=s.roster(names,terms,ix)
    assert len(g['field'])==4187 and len(g['expanded'])==4346
    assert len(g['history1080'])==2882 and len(g['restored'])==3015
    assert len(g['controls'])==92
    assert all('tails1091' not in terms[j] for j in g['field'])
    assert all('dilution1080' not in terms[j] for j in g['history1080'])
