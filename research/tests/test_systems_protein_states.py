import numpy as np
import pytest
from scipy.stats import poisson
from scripts import systems_protein_states as model


def sample():
    rng=np.random.default_rng(854)
    return [rng.poisson(1.7,(160+i,5)).astype(int) for i in [3,20,40]]


@pytest.mark.parametrize('mode,cols',[('separate',288),('linked',96),('constant',96)])
def test_exact_posterior_and_visible_conditioning(mode,cols):
    x=sample()[0][:7]
    lam=model.grid(mode,np.linspace(.2,2.,5),np.arange(1.,6.))
    w=np.arange(1.,33)
    w/=w.sum()
    rates=lam['background']+lam['signal']
    assert rates.shape==(cols,5)
    prior=w[lam['ids']]*lam['weights']
    assert abs(prior.sum()-1)<1.e-14
    exact=poisson.pmf(x[:,None],rates).prod(2)*prior
    exact/=exact.sum(1,keepdims=True)
    p,discard,_=model.posterior(x,w,lam)
    np.testing.assert_allclose(p,exact,atol=2.e-15)
    empty=poisson.pmf(0,rates).prod(1)*prior
    np.testing.assert_allclose(discard,len(x)*empty/(1-empty.sum()))
    assert np.all(lam['a']==lam['s'])==(mode=='linked')
    assert np.all(lam['a']==1)==(mode=='constant')


def test_update_by_literal_latent_count_allocation():
    xs=[np.array([[2,1,1,0,1],[1,1,2,1,0]])]
    b=np.full(5,.4)
    u=np.full(5,1.2)
    prior=np.full((1,32),1/32)
    lam=model.grid('separate',b,u)
    weight,empty,_=model.posterior(xs[0],prior[0],lam)
    numer=np.full((2,5),.01)
    denom=numer.copy()
    cells=np.full(32,.25)
    for k,j in enumerate(lam['ids']):
        size=weight[:,k].sum()+empty[k]
        cells[j]+=size
        denom[0]+=size*lam['a'][k]
        denom[1]+=size*lam['s'][k]*model.BITS[j]
        for x,mass in zip(xs[0],weight[:,k]):
            fraction=lam['background'][k]/(lam['signal'][k]+lam['background'][k])
            numer[0]+=x*mass*fraction
            numer[1]+=x*mass*(1-fraction)
    b2,u2,prior2=model.step(xs,lam,prior)
    np.testing.assert_allclose([b2,u2],numer/denom)
    np.testing.assert_allclose(prior2[0],cells/cells.sum())


def test_independent_inputs_reference_and_marker_mask():
    rng=np.random.default_rng(812)
    xs=sample()
    for x in xs:
        x[:,0]+=1
    refs=[rng.poisson(2,(128,6)) for x in xs]
    z,diagnostics=model.views(xs,refs)
    zz,_=model.views(xs,[np.roll(y,1,axis=0) for y in refs])
    assert len(diagnostics)==3
    for v,u in zip(z,zz):
        assert v.shape[1:]==(4,33) and np.isfinite(v).all()
        np.testing.assert_array_equal(v[:,:,:21],u[:,:,:21])
        np.testing.assert_allclose(v.mean(0),0.,atol=1.e-12)
        assert np.max(abs(v[:,:,21:]-u[:,:,21:]))>.001
    from scripts import systems_protein_rebuild_run as prev
    names=[prev.model.roster(prev.original())[i] for i in model.DIRECT]
    p=rng.random((177,len(z[0]),6))
    v=model.design(z[0],p,names)
    active=model.groups()
    assert v.shape==(len(z[0]),6,260)
    assert len(active['states_joint'])==65 and not active['states_none']
    unique=np.setdiff1d(active['states_joint'],active['states_no_cd4'])
    assert len(unique)==21 and not v[:,1:,unique].any()
    assert not set(active['states_raw'])&set(active['states_joint'])
    assert np.max(abs(v.mean(0)))<1.e-12


def test_repeated_profiles_and_missing_rows():
    x=np.ones((250,5),int)
    v,note=model.views([x],[np.zeros((128,6),int)])
    assert abs(v[0]).max()<1.e-12
    x[-1]=0
    with pytest.raises(ValueError):
        model.views([x],[np.zeros((128,6),int)])


def test_refuse_poison():
    good=np.ones((8,6,80))
    good[5]=0.
    bank=np.zeros((218,50,6))
    bank[176:]=np.nan
    bank[181]=1.
    assert model.select(bank,good).sum()==300
    good[5,0,0]=.01
    with pytest.raises(ValueError):
        model.select(bank,good)
