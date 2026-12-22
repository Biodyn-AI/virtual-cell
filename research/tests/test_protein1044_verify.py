import numpy as np
import pytest
from scripts import protein1044_verify as check
from scripts import systems_protein_shared_rank_score as screen


def test_replay_checks_all_five_direct_comparisons_and_detects_a_corrupt_tail():
    rng = np.random.default_rng(952)
    labels = ['coalitions1031','orderflow991','shared1037','conditional1041',
              'conditional1041/direct_joint','constant']
    columns = check.review.names(check.METHODS,True)
    base = rng.uniform(.53,.67,(4,len(labels)))
    novel = rng.uniform(.5,.8,(4,len(columns)))
    sizes = [19,87]
    stress = dict(best=.37,omitted=np.full(4,.4),draws={k:np.full(k,.38) for k in sizes},winner='stress')
    rows = screen.evaluate(base,labels,[5],novel,columns,0,stress,
                           lambda m,w:(w@m[:,:-1]/4).min(1),sizes)
    rows.pop(screen.DIRECT)
    counts = {n:screen.old.ceiling.counts(4,0,n) for n in sizes}
    for i in [2,3]:
        rows[labels[i]] = screen.old.base.fixed(novel[:,0],base[:,i],labels[i],counts)
    for k,j in zip(('direct','median','uniform'),(7,8,9),strict=True):
        rows[k+'_vs_original'] = screen.old.base.fixed(novel[:,j],base[:,4],labels[4],counts)
        if j>7:
            rows['direct_vs_'+k] = screen.old.base.fixed(novel[:,7],novel[:,j],columns[j],counts)
    def rescan(matrix,weights):
        return (weights@(matrix[:,:-1]-matrix[:,[-1]])).min(1)
    args = (0,base,labels,novel,columns,stress,rows,rescan,sizes)
    check.verify_site(*args)
    assert len(rows)==33 and rows['full']['rivals']==len(labels)+117
    rows['uniform_vs_original']['intervals'][87]['99.375'][0] -= .1
    with pytest.raises(AssertionError):
        check.verify_site(*args)
    rows['uniform_vs_original']['intervals'][87]['99.375'][0] += .1
    rows['direct_vs_median']['omissions'][1] += .1
    with pytest.raises(AssertionError):
        check.verify_site(*args)


def test_control_losses_only_disqualify_their_pair_but_primary_losses_veto_all():
    def record():
        return dict(gain=1.,omissions=[.2,.1],absolute={'16384':{'97.5':[.2,.6]},'65536':{'97.5':[.3,.7]}})
    keys = ['previous','full','transport1044/identity','transport1044/uniform','transport1044/reverse',
            'direct_vs_original','direct_vs_median','direct_vs_uniform']
    rows = {site:{k:record() for k in keys} for site in check.prior.SITES}
    assert check.verdict(rows)['attribution']['qualifies']
    rows['Stanford']['direct_vs_original']['absolute']['16384']['97.5']=[-.6,-.3]
    verdict = check.verdict(rows)
    assert verdict['qualifies'] and verdict['attribution']['qualifies']
    assert len(verdict['pairs'])==3 and len(verdict['attribution']['pairs'])==2
    assert not verdict['attribution']['adverse']
    rows['Miami']['transport1044/reverse']['omissions'][1]=-.2
    rows['CAVA']['transport1044/identity']['gain']=0.
    assert not check.verdict(rows)['attribution']['qualifies']
    rows['Berlin']['full']['absolute']['65536']['97.5']=[-.2,-.01]
    assert check.verdict(rows)['adverse']==['Berlin']
    assert not check.verdict(rows)['qualifies']
