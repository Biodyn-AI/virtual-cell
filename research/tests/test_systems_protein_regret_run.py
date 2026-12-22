"""Artificial mini-panels and model names only."""
import numpy as np
from scripts import systems_protein_regret_run as run


def synthetic():
    p=run.prior
    base=list(p.CONVENTIONAL+p.PUBLIC+p.support.SOURCES)
    return [*base,*[f'x{i}' for i in range(len(base),353)],'support',*run.rank.METHODS,
            *run.recent.model.METHODS,*run.model.METHODS]


def test_fields_all_pairs_and_reference_scope():
    labels=synthetic()
    names,spec=run.rank.field(labels)
    groups=run.fields(labels,names,spec)
    count=lambda n:n+3*n*(n-1)//2
    assert len(labels)==397
    assert len(groups['full'])==count(397)-1
    assert len(groups['eligible'])==count(396)
    assert len(groups['references'])==count(69)-1
    assert len(groups['combined'])==590
    assert len(groups['singles'])==396
    assert len(groups['prior831'])==count(362)
    assert len(groups['prior845'])==count(371)
    assert [names[i] for i in groups['prior845']]==run.rank.field(labels[:371])[0]
    assert names.index('25:regret_global+regret_joint') in groups['references']
    assert names.index('transport_joint') not in groups['references']
    assert names.index('transport_direct') in groups['references']
    assert names.index('expected_joint') in groups['references']
    assert names.index('expected_full') not in groups['references']
    assert names.index('regret_joint') not in groups['full']
    assert names.index('regret_joint') not in groups['references']


def test_join_without_duplicating_legacy_arrays():
    x=np.arange(4*6*20,dtype=float).reshape(4,6,20)
    old=np.array([0,2,7,9,10,11,14,18])
    fresh=np.setdiff1d(np.arange(20),old)
    for i in range(7):
        restored=run.panel(x[:,:,old],x[:,:,fresh],old,fresh,i)
        np.testing.assert_array_equal(restored,x[:,i-1] if i else x.mean(1))


def test_repeat_after_restricted_win_and_paired_decision():
    names=['a','b',run.model.NOMINEE]
    fields={'full':[0,1],'references':[1],**{k:[0] for k in run.model.CONTROLS}}
    def score(x,names,draws=16384,protocol=None):
        assert protocol==855
        loss=1. if len(names)==2 else -1.
        return dict(gain=loss,interval97_5=[loss-.1,loss+.1],leave_one_gain=[loss]*2)
    result=run.assess(np.ones((2,3)),names,fields,score,list(fields))
    assert all(list(v)==['16384','65536'] for v in result.values())
    sites={site:result for site in run.prior.SITES}
    assert run.verdict(sites)['references']['passes']
    assert not run.verdict(sites)['historical']['passes']
    for site in sites:
        sites[site]={k:dict(v) for k,v in result.items()}
        sites[site]['full']=dict(result['references'])
    assert run.verdict(sites)['attribution']['passes']
    sites['CAVA']['full']['65536']=dict(result['full']['65536'])
    assert not run.verdict(sites)['historical']['passes']
