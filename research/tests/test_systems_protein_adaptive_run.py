import pytest
from scripts import systems_protein_adaptive_run as run


def test_complete_roster_with_order_and_earlier_recovery():
    names=run.previous.model.roster(run.previous.original())+list(run.previous.model.ADDITIONS)+list(run.model.METHODS)
    labels,spec,fields=run.fields(names)
    assert len(names)==227 and len(labels)==77180
    assert len(fields['previous'])==71177
    assert len(fields['full'])==77179
    assert len(fields['eligible'])==226+3*226*225//2
    assert len(fields['public'])==590
    assert len(fields['single'])==218
    old=run.previous.fields(names[:218])[0]
    assert [labels[i] for i in fields['previous']]==old
    assert 218 not in fields['full'] and not (spec[fields['eligible'],:2]==218).any()


def test_refuse_training_on_excluded_site_or_poisoned_receipt():
    receipt=dict(pair=['Stanford','Berlin'],allowed=['Miami','Melbourne','CAVA','Immuno'],
                 inner={k:dict(training=run.previous.model.eligible(('Stanford','Berlin'),k))
                        for k in ('Miami','Melbourne','CAVA','Immuno')})
    assert run.training(0,receipt,'Miami')==['Melbourne','CAVA','Immuno']
    with pytest.raises(ValueError):
        run.training(0,receipt,'Berlin')
    receipt['inner']['Miami']['training'][0]='Berlin'
    with pytest.raises(ValueError):
        run.training(0,receipt,'Miami')


def test_disjoint_decisions_and_failure_retained():
    def case(x):
        return dict(gain=x,omissions=[x],absolute={n:{'97.5':[x-.4,x+.4]} for n in run.ceiling.DRAWS})
    claims={k:{g:case(1. if i<2 else 0.) for g in ['full','previous','adaptive_no_person',
             'adaptive_shuffled','adaptive_context']} for i,k in enumerate(run.prior.SITES)}
    assert run.decision(claims)['qualifies']
    assert run.decision(claims)['attribution']['qualifies']
    claims['Immuno']['adaptive_no_person']=case(-1.)
    assert not run.decision(claims)['attribution']['qualifies']
    claims['Stanford']['full']['omissions'][0]=-.01
    assert not run.decision(claims)['qualifies']


def test_complete_feature_inventory_and_finite_projected_predictions():
    import numpy as np
    names=run.previous.model.roster(run.previous.original())
    rnd=np.random.default_rng(942)
    p=rnd.uniform(.15,.85,(215,31,6))
    anchor=run.model.anchor(names,p)
    entries=[run.model.prepare(rnd.poisson(3,(159,5)),rnd.poisson(5,(128,6)),anchor) for _ in range(2)]
    z,groups=run.model.design(entries,0,names,p)
    assert list(groups)==list(run.model.METHODS)
    assert len(groups['adaptive_kernel'])==len(groups['adaptive_joint'])+96
    truth=rnd.uniform(size=(31,6))
    gram=run.model.moments(p,z,truth)
    np.testing.assert_allclose(gram[:215,:215],run.previous.model.gram(p,truth).mean(0),atol=2e-15)
    w,stats=run.model.fit(np.stack([gram]*4),groups,names,np.full(4,.08))
    assert len(stats)==7
    pred=run.model.predict(p,z,w)
    assert pred.shape==(9,31,6)
    np.testing.assert_allclose(pred.mean(1),.5,atol=2e-13)
    for k,j in enumerate(run.model.METHODS):
        assert not w[k,215:][np.setdiff1d(np.arange(z.shape[2]),groups[j])].any()
