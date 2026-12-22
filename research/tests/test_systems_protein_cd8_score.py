import numpy as np
from scripts import systems_protein_cd8_score as score


def test_loss_equals_literal_mixture():
    rng=np.random.default_rng(42)
    p=rng.random((19,6))
    y=rng.random(19)
    labels,spec=score.combinations(list('abcdef'))
    fast=score.losses(p,y,spec)
    expected=[np.mean((a*p[:,i]+(1-a)*p[:,j]-y)**2) for i,j,a in spec]
    np.testing.assert_allclose(fast,expected,rtol=0.,atol=1.e-14)
    assert len(labels)==51 and labels[6]=='a+b' and labels[-1]=='75:e+f'


def test_complete_nested_competitions():
    names=score.model.NAMES+score.inputs.PUBLIC+score.dpt.METHODS
    labels,spec=score.combinations(names)
    groups=score.fields(names,spec)
    assert len(labels)==1247
    assert len(groups['full'][1])==1000
    assert len(groups['expanded'][1])==1246
    assert len(groups['nonpublic'][1])==781
    assert len(groups['reference'][1])==22+3*231-1
    assert len(groups['separate'][1])==25+3*300
    j=names.index('cd8_conditional')
    assert all(j not in spec[i][:2] for i in groups['separate'][1])
    assert groups['diagnostic_full'][0]==names.index('diagnostic883')
    assert not any('dpt_' in labels[i] for i in groups['full'][1])


def test_bootstrap_exact_competitor_reselection_and_omissions():
    rng=np.random.default_rng(302)
    panel=rng.uniform(.012,.099,(5,17))
    labels=list('abcdefghijklmnopq')
    groups={'test':(2,[1,5,8,11,15]),'fixed':(5,[4])}
    out=score.assess(panel,labels,groups,3,sizes=(1000,))
    draws=np.random.default_rng([866,3,1000]).multinomial(5,np.full(5,.2),1000)
    for k,(j,ids) in groups.items():
        sampled=np.array([np.repeat(panel,w,axis=0).mean(0) for w in draws])
        rival=sampled[:,ids].min(1)
        gain=(rival-sampled[:,j])/rival*100
        expected=np.quantile(gain,[.05/12,1-.05/12])
        np.testing.assert_allclose(out[k]['percent_limits']['1000']['family'],expected,atol=1.e-12)
        omitted=[]
        for i in range(len(panel)):
            point=np.delete(panel,i,axis=0).mean(0)
            best=min(point[ids])
            omitted.append(100*(best-point[j])/best)
        np.testing.assert_allclose(out[k]['omissions'],omitted,atol=1.e-12)


def test_disjoint_decision_blocks():
    def case(x):
        return dict(gain=x,omissions=[x],limits={'16384':{'family':[x,x]},'65536':{'family':[x,x]}})
    panels={s:{k:case(1. if i in (0,1) else 0.) for k in ('full','separate','reference')}
            for i,s in enumerate(score.inputs.SITES)}
    assert score.decision(panels)['qualifies']
    panels['CAVA']['full']=case(-1.)
    assert not score.decision(panels)['qualifies']
    panels['Berlin']['separate']['omissions'][0]=-.1
    assert not score.decision(panels)['pairs']
