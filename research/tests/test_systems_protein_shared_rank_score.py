"""Synthetic tests for the frozen-field screen. Never open a receiving outcome."""
from itertools import combinations
import numpy as np
import pytest
from scripts import systems_protein_shared_rank_score as score

NAMES = ['model'+str(i) for i in range(10)]


def test_new_pairs_mix_predictions_before_scoring():
    rng = np.random.default_rng(1037)
    pred,truth = rng.random((10,20,6)),rng.random((20,6))
    labels,loss = score.losses(pred,truth,NAMES)
    choices = dict(zip(NAMES,pred))
    for prefix,w in (('',.5),('25:',.25),('75:',.75)):
        for i,j in combinations(range(1,10),2):
            choices[prefix+NAMES[i]+'+'+NAMES[j]] = w*pred[i]+(1-w)*pred[j]
    assert len(labels)==118 and labels==list(choices)
    direct = [((y-truth)**2).mean() for y in choices.values()]
    np.testing.assert_allclose(loss,direct,atol=2.e-15,rtol=0.)


def example():
    return dict(ids=np.arange(12),ends=np.array([5,12]),pred=np.full((10,12,6),.5))


def test_packet_binds_ids_and_each_participant():
    f = example()
    score.validate(f,example(),2)
    for k,item in [('ids',np.arange(12)[::-1]),('ends',[6,12]),('pred',np.zeros((10,12,6))),
                   ('pred',np.zeros((10,12,5))),('pred',np.full((10,12,6),np.nan))]:
        with pytest.raises(ValueError):
            score.validate(f|{k:item},example(),2)


def test_pooled_best_reselected_per_person_and_draw():
    labels = ['coalitions1031','orderflow991','public']
    methods = NAMES+['remaining_mix']
    panel = np.array([[.4,.8,.8],[.8,.4,.7],[.7,.3,.8]])
    z = np.full((3,len(methods)),.9)
    z[:,0],z[:,1],z[:,-1] = .42,.71,[.6,.6,.1]
    draws = {9:score.old.ceiling.counts(3,0,9),30:score.old.ceiling.counts(3,0,30)}
    def sampled(v,count):
        return (count@v[:,:-1]/3).min(1)
    stress = dict(best=.37,omitted=np.full(3,.4),draws={k:np.full(k,.38) for k in draws},winner='stress')
    rows = score.evaluate(panel,labels,[2],z,methods,0,stress,sampled,tuple(draws))
    assert len(rows)==27 and rows['full']['winner']=='remaining_mix'
    direct = rows['joint_vs_independent']
    assert direct['winner']=='model2' and direct['loss']==pytest.approx(.71)
    assert direct['rival']==pytest.approx(.9)
    assert rows['previous']['winner']=='orderflow991'
    assert rows['historical']['rank'] is None and rows['historical']['rivals']==236215
    assert rows['public']['winner']=='public' and rows['controls']['rivals']==10
    assert rows['previous/model0']==rows['previous']
    assert rows['model1']['winner']=='model1'
    competitors = np.column_stack([panel,z[:,1:]])
    q = rows['full']
    assert q['rivals']==competitors.shape[1] and q['rank']==1
    ref = np.array([np.delete(competitors,i,axis=0).mean(0).min() for i in range(3)])
    np.testing.assert_allclose(q['omissions'],100*(1-.42/ref),atol=1.e-12)
    for size,counts in draws.items():
        minima = sampled(np.c_[competitors,z[:,0]],counts)
        for level in ('95','97.5','99.375'):
            p = (1.-float(level)/100.)*.5
            for key,vals in [('absolute',minima-.42),('intervals',100*(1-.42/minima))]:
                np.testing.assert_allclose(q[key][size][level],np.quantile(vals,[p,1-p]),atol=2e-12)


def test_screen_only_requires_all_omissions_both_schedules_and_an_original_pair():
    def row():
        return dict(gain=1.,omissions=[.01,.02],absolute={n:{'97.5':[.2,1.]} for n in (16384,65536)})
    rows = {site:{k:row() for k in ('full','previous','orderflow991','shared1037/displaced','joint_vs_independent')}
            for site in score.old.prior.SITES}
    assert score.decision(rows)['qualifies'] and score.decision(rows)['attribution']['qualifies']
    rows['Stanford']['joint_vs_independent']['absolute'][65536]['97.5']=[-.6,-.2]
    assert score.decision(rows)['qualifies'] and not score.decision(rows)['attribution']['qualifies']
    for site in score.old.prior.SITES[::2]:
        rows[site]['previous']['omissions'][0]=0.
    assert not score.decision(rows)['qualifies']
    rows['Stanford']['previous']=row()
    rows['Stanford']['full']['absolute'][65536]['97.5'][0]=0.
    assert not score.decision(rows)['qualifies']
    rows['Stanford']['full']=row()
    rows['CAVA']['full']['absolute'][16384]['97.5']=[-.6,-.2]
    assert not score.decision(rows)['qualifies']
