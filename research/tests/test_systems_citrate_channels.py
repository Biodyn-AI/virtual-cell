"""Checks of the conditional one-label extension, edge terms and TV bounds."""
import numpy as np
import pytest
from scipy.optimize import linprog

from scripts import systems_citrate_channels as m
from scripts import systems_citrate_channels_score as score


def test_recover_one_carbon_under_dilution_and_missingness():
    rng = np.random.default_rng(23)
    u = rng.dirichlet(np.ones(4),41)
    p = np.linspace(0.,1.,len(u))
    expected = np.stack([np.convolve(row,[1-a,a]) for row,a in zip(u,p,strict=True)])
    dilution = rng.uniform(.03,.95,len(u))
    v = expected*dilution[:,None]
    v[:,0] += 1.-dilution
    np.testing.assert_allclose(m.extend(u,p),expected,atol=1.e-14)
    np.testing.assert_allclose(m.estimate(u,v),p,atol=1.e-12)
    np.testing.assert_allclose(m.estimate(np.eye(4)[:1],v[:1]),0.)
    np.testing.assert_allclose(m.estimate(u[:1],np.eye(5)[:1]),0.)
    with pytest.raises(ValueError):
        m.estimate(u,-v)


def test_route_convolutions_and_fallbacks():
    rng = np.random.default_rng(273)
    u,v,g,a,b = [rng.dirichlet(np.ones(j),6) for j in (4,5,6,3,5)]
    p = m.estimate(u,v)
    u[0] = np.eye(4)[0]
    g[1] = np.eye(6)[0]
    profiles = m.routes(u,g,a,b,p)
    for i,probability in enumerate(p):
        single = [1-probability,probability]
        laws = [np.convolve(g[i],single),np.convolve(np.convolve(u[i],single),a[i]),
                np.convolve(b[i],a[i])]
        for j,(shape,confidence) in enumerate(profiles):
            heavy = laws[j][1:]
            total = heavy.sum()
            if total>0:
                np.testing.assert_allclose(shape[i],heavy/total,atol=1.e-13)
            valid = (j,i) not in ((0,1),(1,0))
            assert confidence[i]==pytest.approx(total/(total+.02) if valid else 0.)


def test_edge_direction_conservation_and_cancellation():
    start = np.ones((3,6))/6
    q = start.copy()
    q[:,0] -= .1
    q[:,1] += .1
    weight = np.array([1.,0.,.5])
    edge = m.flow(start,m.odds(q)-m.odds(start),weight)
    assert edge.shape==(3,6,9)
    assert edge[0,0,0]<0 and edge[0,1,0]>0
    np.testing.assert_allclose(edge.sum(1),0.,atol=1.e-15)
    np.testing.assert_allclose(edge[1],0.)
    np.testing.assert_allclose(edge[2],.5*edge[0])
    np.testing.assert_allclose(m.flow(start,np.zeros((3,9)),weight),0.)
    block = m.block(edge,np.array([True,False,True]),np.array([.5,.5]),'full')
    assert block.shape==(3,6,11)
    np.testing.assert_allclose(block[:,:,:2],m.block(edge,np.array([True,False,True]),
        np.array([.5,.5]),'shared'))


def test_exact_best_per_channel_by_linear_program():
    rng = np.random.default_rng(712)
    p,t,q = rng.dirichlet(np.ones(6),(3,12))
    q[0] = p[0]
    q[1] = t[1]
    truth = score.bound(p-t,q-t)
    eye = np.eye(6)
    for x,y,z,best in zip(p,q,t,truth,strict=True):
        # Directly optimize the chosen profile. TV is half the sum of absolute deviations.
        trial = linprog(np.r_[np.zeros(6),np.full(6,.5)],
                         A_ub=np.block([[eye,-eye],[-eye,-eye]]),b_ub=np.r_[z,-z],
                         A_eq=np.r_[np.ones(6),np.zeros(6)][None],b_eq=[1.],
                         bounds=list(zip(np.minimum(x,y),np.maximum(x,y)))+[(0.,None)]*6,
                         options={'threads':1})
        assert trial.success and abs(trial.fun-best)<1.e-10


def test_held_exclusion_paired_signals_and_roster():
    rng = np.random.default_rng(950)
    n = 15
    d = np.arange(n)//2
    mass = rng.uniform(.1,.4,n)
    def packet():
        parts = [rng.dirichlet(np.ones(w),n) for w in (4,5,6,4,5,6,4,5,6)]
        return np.column_stack([*parts[:2],1.-mass,*parts[2:]])
    a,b = packet(),packet()
    known = rng.dirichlet(np.ones(6),n)*mass[:,None]
    full = np.column_stack([a,a-b,known])
    context,p = m.contexts(full,[4,5,6],a.shape[1])
    assert p.shape==(2,n) and p.min()>=0 and p.max()<=1
    nested = mass[:,None,None]*rng.dirichlet(np.ones(6),(len(d),6))
    outer = nested.copy()
    y = mass[:,None]*rng.dirichlet(np.ones(6),len(d))
    held = d==2
    nested[held] = np.nan
    args = (held,d,nested,outer,y,context)
    with pytest.raises(ValueError):
        m.fit(*args)
    y[held] = np.nan
    pred,anchor,gap = m.fit(*args)
    assert pred.shape==(8,2,6) and pred.min()>=0 and gap<1.e-8
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    assembled = np.where(held[:,None,None],outer,nested)
    outer[~held] = np.nan
    # Require identical inputs. The linear solve can differ by one rounding unit.
    np.testing.assert_array_equal(np.where(held[:,None,None],outer,nested),assembled)
    np.testing.assert_allclose(pred,m.fit(*args)[0],atol=1.e-14,rtol=0.)
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='channels950'
    assert score.REFERENCES==score.prior_test.REFERENCES+['anchor945']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('channels950/','') for i in group['eligible'])


def test_scored_bank_retains_names_and_separates_optimistic_limit(tmp_path,monkeypatch):
    rng = np.random.default_rng(692)
    n = 6
    d = np.repeat(np.arange(3),2)
    rows = np.arange(n)
    truth = rng.dirichlet(np.ones(6),n)
    errors = rng.dirichlet(np.ones(6),(n,len(score.REFERENCES)))-truth[:,None]
    pred = rng.dirichlet(np.ones(6),(len(m.NAMES),n))
    file = tmp_path/'mock_pred.npz'
    np.savez(file,names=m.NAMES,pred=pred,roster='toy',rows=rows)
    (tmp_path/'scores').mkdir()
    # Pure aggregation test with a short synthetic schedule.
    weights = np.vstack([np.ones(3)/3,(1-np.eye(3))/2,np.eye(3)])
    previous = weights@score.old.average(d,abs(errors).sum(2)*.5)
    def history(*_):
        return (d,truth,np.ones(n),rows,'toy',errors,score.REFERENCES,previous.min(1),
                score.REFERENCES[previous[0].argmin()],len(score.REFERENCES),weights,[])
    monkeypatch.setattr(score,'history',history)
    monkeypatch.setattr(score.old,'verified_minimum',lambda x,w:(w@x).min(1))
    records,drops,points,bounds,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==21*6 and len(drops)==21*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)
