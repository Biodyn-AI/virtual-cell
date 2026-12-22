import numpy as np
import pytest
from scripts import systems_protein_states_run as run


def test_full_roster_order_and_competition():
    names=run.previous.model.roster(run.previous.original())+list(run.previous.model.ADDITIONS)+list(run.adaptive.model.METHODS)
    labels,_,keys=run.fields(names+list(run.model.METHODS))
    assert len(names)==227 and len(labels)==83426
    assert len(keys['full'])==83425 and len(keys['eligible'])==235+235*234*3//2
    assert len(keys['previous'])==77180 and len(keys['public'])==590
    assert [labels[i] for i in keys['previous']]==run.adaptive.fields(names)[0]


def test_fitting_excludes_both_sites():
    scores={}
    for i,k in enumerate(run.prior.SITES):
        scores[k]={name:dict(gain=1.,omissions=[.5],absolute={'16384':{'97.5':[.2,1.]},
                    '65536':{'97.5':[.1,1.]}}) for name in ('full','previous','states_linked','states_constant','states_raw')}
    assert run.decision(scores)['attribution']['qualifies']
    scores['Stanford']['states_constant']['absolute']['65536']['97.5']=[-1.,-.1]
    assert run.decision(scores)['qualifies']
    assert not run.decision(scores)['attribution']['qualifies']
    with pytest.raises(ValueError):
        run.previous.targets(object(),run.previous.model.eligible(('Miami','Melbourne')),'Miami','invalid')


def test_training_replay_and_emergency_stop():
    rng=np.random.default_rng(21)
    f=rng.normal(size=(4,215,5))
    g=f@f.transpose(0,2,1)
    ids=run.model.DIRECT
    new=g[:,ids,:][:,:,ids].copy()
    assert run.replay(new,g)==0
    new[0,0,1]+=.0002
    with pytest.raises(ValueError):
        run.replay(new,g)


def test_synthetic_fit_and_projection_all_controls():
    rng=np.random.default_rng(763)
    p=rng.random((177,56,6))
    names=[run.previous.model.roster(run.previous.original())[i] for i in run.model.DIRECT]
    v=rng.normal(size=(56,4,33))
    z=run.model.design(v,p,names)
    matrix=run.model.adaptive.moments(p,z,rng.random((56,6)))
    g=np.stack([matrix]*4)
    d=np.array([run.previous.model.denominator(x[None,:177,:177]) for x in g])
    weights,checks=run.model.fit(g,d,names)
    assert len(checks)==7 and not weights[5,177:].any()
    assert abs(weights[:,:177].sum(1)-1.).max()<2.e-12
    y=run.model.adaptive.predict(p,z,weights)
    assert y.shape==(9,56,6)
    assert np.max(abs(y.mean(1)-.5))<2.e-13
    for j,k in enumerate(run.model.METHODS):
        assert not weights[j,177:][np.setdiff1d(np.arange(260),run.model.groups()[k])].any()
