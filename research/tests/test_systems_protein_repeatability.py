"""Small exact checks for the matched historical rank challenge."""
import numpy as np
import pytest
from scripts import systems_protein_repeatability as m
from scripts import systems_protein_repeatability_score as score


def test_repeated_forecast_validates_each_boundary_and_exact_axes():
    axes=[np.array([3,5]),np.array([7])]
    packet=dict(ids=np.array([3,5,7]),pred=np.full((8,3,6),.5),ends=np.array([2,3]),names=np.array(m.RAW))
    parts=m.align(packet,axes)
    assert [z.shape for z in parts]==[(8,2,6),(8,1,6)]
    for key,value in [('ids',[5,3,7]),('ends',[1,3]),('pred',np.zeros((8,3,6))),('names',m.RAW[::-1])]:
        with pytest.raises((ValueError,AssertionError)):
            m.align(dict(packet,**{key:np.asarray(value)}),axes)


def test_swapping_one_term_keeps_original_denominator_and_no_others(monkeypatch):
    rng=np.random.default_rng(814)
    matrices=rng.normal(size=(4,293,293))
    products=matrices@matrices.transpose(0,2,1)
    scale=np.array([.3,.5,.1,.4])
    calls=[]
    def track(block,n,robust):
        assert n==216 and robust
        calls.append(block)
        return np.r_[np.zeros(215),1.,np.zeros(70)],{}
    monkeypatch.setattr(m.old.model,'profile',track)
    w,_=m.fit(products,scale)
    assert len(calls)==5
    for j,k in enumerate(('full','single','shuffled','initial','displaced')):
        pos=m.RAW.index('twins959/'+k)
        ids=[*range(215),285+pos,*range(215,285)]
        np.testing.assert_array_equal(calls[j],(products/scale[:,None,None])[:,ids,:][:,:,ids])
        assert w[j,285+pos]==1 and np.count_nonzero(w[j])==1
    with pytest.raises(ValueError):
        m.fit(products,[0,1,1,1])


def test_scalar_and_half_control():
    rng=np.random.default_rng(123)
    a=rng.random((8,6))
    b=rng.random((8,6))
    observed=2*a-b
    terms=m.scalar_terms(a,b,observed)
    alpha=m.signed(np.tile(terms,(4,1)),np.ones(4))
    assert -1.<alpha<0.
    assert abs(alpha*(np.mean((b-a)**2)+.035)-np.mean((observed-a)*(b-a)))<1.e-13
    bank=np.concatenate([np.full((215,8,6),.5),np.zeros((70,8,6))])
    forecasts=np.full((8,8,6),.5)
    forecasts[-1,:,0]=np.arange(.0625,1.,.125)
    weights=np.zeros((5,293))
    weights[:,0]=1.
    pred=m.assemble(bank,forecasts,bank[0],weights,alpha)
    assert pred.shape==(15,8,6)
    np.testing.assert_allclose(pred[5],.5*(bank[0]+forecasts[-1]))
    np.testing.assert_allclose(pred[6],bank[0]+alpha*(forecasts[-1]-bank[0]))
    np.testing.assert_array_equal(pred[7:],forecasts)


def test_roster_includes_every_mixture_and_public_bank():
    public=list(score.prior.PUBLIC)+list(score.prior.CONVENTIONAL)
    labels=public+[f'x{k}' for k in range(236-len(public))]+m.NAMES
    names,_,fields=score.fields(labels)
    assert len(names)==94376 and len(fields['previous'])==83426 and len(fields['full'])==94375
    assert len(fields['eligible'])==93625 and len(fields['public'])==590
    assert len(fields['single'])==236 and len(fields['individuals'])==250
    assert all(m.NAMES[0] not in names[i].split('+') for i in fields['eligible'])
    assert m.NAMES[0]+'+'+m.NAMES[-1] in names
    with pytest.raises(ValueError):
        score.fields(labels[:-1])


def test_both_intervals_omissions_and_any_adverse_lab_veto():
    def row(lo=1.,hi=2.,drop=1.):
        return dict(gain=1.,absolute={n:{'97.5':[lo,hi]} for n in (16384,65536)},omissions=[drop])
    keys=('full','previous',*m.NAMES[1:3],m.NAMES[4])
    results={s:{k:row() for k in keys} for s in score.prior.SITES}
    assert score.decision(results)['attribution']['qualifies']
    results['CAVA'][m.NAMES[1]]=row(-2.,-1.)
    assert score.decision(results)['qualifies'] and not score.decision(results)['attribution']['qualifies']
    results['CAVA']['full']=row(-2.,-1.)
    assert not score.decision(results)['qualifies']
    for site in score.prior.SITES[::2]:
        results[site]['full']=row(drop=-.1)
    assert not score.decision(results)['qualifies']


def test_direct_against_ungrouped_draws(tmp_path,monkeypatch):
    from scripts import systems_protein_ceiling_run as ceiling
    rng=np.random.default_rng(1160)
    public=list(score.prior.PUBLIC)+list(score.prior.CONVENTIONAL)
    labels=public+[k for k in score.FIXED if k not in m.NAMES]
    labels+=[f'x{k}' for k in range(236-len(labels))]+m.NAMES
    names,_,fields=score.fields(labels)
    panel=rng.uniform(.01,.08,(4,len(names)))
    monkeypatch.setattr(ceiling,'ROOT',tmp_path)
    monkeypatch.setattr(ceiling,'DRAWS',(21,33))
    (tmp_path/'analysis').mkdir()
    path=tmp_path/'analysis/mock.npz'
    np.savez(path,omitted=np.full(4,.05),**{str(n):np.full(n,.05) for n in ceiling.DRAWS})
    history=dict(file=score.digest(path),best=.05,winner='dummy',omitted=[.05]*4)
    def sampled(x,counts):
        return (counts@x[:,:-1]).min(1)/len(x)
    rows=score.scores(0,'mock',panel,names,fields,sampled,history)
    for k,ids in fields.items():
        draw=ceiling.counts(4,0,33)/4
        gains=(draw@panel[:,ids]).min(1)-draw@panel[:,236]
        np.testing.assert_allclose(rows[k]['absolute'][33]['97.5'],np.quantile(gains,[.0125,.9875]))
        assert rows[k]['winner']==names[ids[panel[:,ids].mean(0).argmin()]]
    assert len(rows)==34
