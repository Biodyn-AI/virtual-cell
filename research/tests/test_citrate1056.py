"""Synthetic tests for the program exclusion and geometry in study 1056."""
import numpy as np
import pytest
from scripts import citrate1056 as model


def panels():
    rng=np.random.default_rng(16)
    packets={}
    answers={}
    for site in model.SITES:
        n=8
        m=rng.uniform(.02,.5,n)
        t=np.column_stack([rng.dirichlet(np.ones(v),n) for v in (4,5,6,4,5,6)])
        ref=t[np.arange(n)//2*2]
        known=rng.dirichlet(np.ones(6),n)[np.arange(n)//2*2]
        packets[site]=model.packet(t,ref,m,np.full(n,.2),known,np.arange(n)//2)
        answers[site]=m[:,None]*rng.dirichlet(np.ones(6),n)
    return packets,answers


def test_transport_preserves_angle_length_and_recovers():
    rng=np.random.default_rng(3)
    x,y,z=[np.sqrt(rng.dirichlet(np.ones(6),10)) for _ in range(3)]
    v=model.logmap(x,y)
    u=model.transport(x,z,v)
    np.testing.assert_allclose((z*u).sum(1),0.,atol=2.e-15)
    np.testing.assert_allclose((u*u).sum(1),(v*v).sum(1),atol=2.e-15)
    np.testing.assert_allclose(model.transport(z,x,u),v,atol=1.e-14)
    np.testing.assert_allclose(model.expmap(x,v),y*y,atol=1.e-14)
    np.testing.assert_allclose(model.logmap(x,x),0.,atol=2.e-15)


def test_paired_gram_is_psd_with_exact_zero_change():
    p=panels()[0]['Michigan']
    t,r=p['t'],p['r']
    assert np.allclose((t*t).sum(1),1.)
    for mode in ('linear','gaussian','mixed'):
        gram=model.paired(t,r,t,r,mode)
        assert np.min(np.linalg.eigvalsh(gram)) > -1.e-12
        np.testing.assert_allclose(model.paired(t,t,t,r,mode),0.,atol=1.e-15)


def test_complete_program_exclusion_and_mass():
    p,y=panels()
    assert model.sources('Michigan')==('Texas','Kidney')
    assert model.sources('Texas')==model.sources('Kidney')==('Michigan',)
    with pytest.raises(ValueError):
        model.transfer(p,y,'Kidney')
    for target in p:
        permitted={k:y[k] for k in model.sources(target)}
        bank=model.transfer(p,permitted,target)
        assert list(bank)==list(model.NAMES)
        for forecast in bank.values():
            assert forecast.min()>=0.
            np.testing.assert_allclose(forecast.sum(1),p[target]['m'],atol=1.e-12)
        # One held test specimen cannot change another's estimate.
        perturbed={**p,target:{key:value[::-1] for key,value in p[target].items()}}
        reverse=model.transfer(perturbed,permitted,target)
        for key in bank:
            np.testing.assert_allclose(reverse[key][::-1],bank[key],atol=1.e-12)


def test_shared_input_anchor_and_zero_label_fallback():
    p,y=panels()
    q=p['Texas'].copy()
    q['t']=q['r']
    out=model.transfer({**p,'Texas':q},{'Michigan':y['Michigan']},'Texas')
    np.testing.assert_allclose(out['sphere1056'],out['reference'],atol=1.e-12)
    blank=np.zeros((1,30))
    np.testing.assert_allclose(model.condense(blank),np.full((1,6),1/6))
    blank[0,[3,8,18,23]]=1.
    np.testing.assert_allclose(model.condense(blank),np.eye(6)[[5]])


def test_group_field_and_omissions():
    from scripts.citrate1056_score import assess
    p,y=panels()
    bank=model.transfer(p,{'Michigan':y['Michigan']},'Texas')
    points,checks,drops=assess('Texas',p['Texas']['d'],y['Texas'],bank)
    n=len(model.NAMES)
    assert len(points)==n+3*n*(n-1)//2
    assert len(drops)==4*(n-1+4) and len(checks)==6*(n-1+4)
    field=next(q for q in checks if q['comparison']=='field')
    assert field['competitors']==n-1+3*(n-1)*(n-2)//2
    assert field['rival_loss']==pytest.approx(min(q['loss'] for q in points if q['eligible']))
