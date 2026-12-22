"""998. Contract checks before accessing historical data."""
from statistics import NormalDist
import numpy as np
import pandas as pd
import pytest
from test_systems_growth_calibration import earlier
from scripts import systems_growth_copula as m
from scripts import systems_growth_copula_score as score


def sample():
    rng = np.random.default_rng(998)
    donor = rng.integers(10,100,(13,24)).astype(float)
    donor[:,0] = 100.
    q = np.tile([105.,20.,43.5,91.,1.,100.],(2,1))
    return donor,q


def test_tied_scores_and_open_tail():
    d,q = sample()
    f = NormalDist().inv_cdf
    donor,query = m.normal(d,q)
    def single(col,x,held):
        less = sum(v<x for v in col)
        equal = sum(v==x for v in col)
        return f((less+.5*equal+.5*held)/(len(col)+held))
    for j,col in enumerate(d.T):
        np.testing.assert_allclose(donor[:,j],[single(col,x,0) for x in col],atol=1.e-14)
        if j<6:
            np.testing.assert_allclose(query[:,j],[single(col,x,1) for x in q[:,j]],atol=1.e-14)
    np.testing.assert_array_equal(donor[:,0],0.)


def test_conditional_and_inverse():
    d,q = sample()
    x,z = m.normal(d,q)
    moment = np.mean([np.outer(row,row) for row in x],axis=0)
    # Condition through a precision matrix to avoid repeating the implementation.
    K = np.linalg.inv(moment+.1*np.eye(24))
    latent = -np.linalg.solve(K[6:,6:],K[6:,:6]@z.T).T
    expected = []
    for row in latent:
        expected.append([np.quantile(d[:,6+j],NormalDist().cdf(t)) for j,t in enumerate(row)])
    np.testing.assert_allclose(m.conditional(moment,z,d,False),expected,atol=1.e-11)
    np.testing.assert_allclose(m.conditional(np.eye(24),z,d,False)[0],np.median(d[:,6:],0))


def test_measurement_scale_and_change():
    d,q = sample()
    shared = np.eye(24)
    got = m.shifts(d,q,shared,'metric')
    scale = np.maximum(1.,np.std(d,0))
    u = (d-d.mean(0))/scale
    x = (q-d.mean(0)[:6])/scale[:6]
    c = (u.T@u+24*shared)/(len(d)+24)
    fitted = x@np.linalg.solve(c[:6,:6]+.1*np.eye(6),c[:6,6:])
    np.testing.assert_allclose(got,fitted*scale[6:]+d.mean(0)[6:]-np.median(d[:,6:],0))


def test_exclude_own_component_and_displace_outcomes():
    d,q = sample()
    matrices = np.stack([np.eye(24)*j for j in [1,2,4,8]])
    ids = np.array([0,0,1,1])
    np.testing.assert_array_equal(m.between(matrices,ids,0),6.*np.eye(24))
    with pytest.raises(ValueError):
        m.between(matrices,ids,2)
    rotated = np.column_stack([d[:,:6],np.roll(d[:,6:],1,axis=0)])
    np.testing.assert_allclose(m.shifts(d,q,matrices[2],'displaced'),
                               m.shifts(rotated,q,matrices[2],'full'))
    np.testing.assert_allclose(m.shifts(d,q,matrices[0],'local'),
                               m.shifts(d,q,matrices[2],'local'))
    np.testing.assert_allclose(m.shifts(d,q,matrices[2],'shared'),
                               np.zeros((2,18)),atol=1.e-12)


def test_robust_projection_and_unsupported():
    rng = np.random.default_rng(88)
    n,mdev = 144,100
    features = rng.normal(size=(n,20))
    p = rng.normal(70.,12.,size=(n,10))
    singles = rng.normal(40.,12.,size=(n,6))
    counts = np.arange(n)%60
    w = np.full(mdev,1./mdev)
    x,b = m.design(features,p,singles,counts,w,'full')
    assert x.shape==(n,60) and b.shape==(18,60)
    np.testing.assert_array_equal(x[counts<3],0.)
    # Changing a later query does not influence another or any fitted coefficient.
    features[-1] += 100
    p[-1] -= 50
    singles[-1] -= 25
    reduced,again = m.design(features,p,singles,counts,w,'full')
    np.testing.assert_array_equal(x[:-1],reduced[:-1])
    np.testing.assert_array_equal(again,b)
    for mode,width in [('center',12),('margins',6),('raw',30),('excess',30)]:
        assert m.design(features,p,singles,counts,w,mode)[0].shape==(n,width)


def test_canonical_pair_order_and_no_query_communication():
    rng = np.random.default_rng(558)
    ids = np.repeat(np.arange(8),5)
    frame = pd.DataFrame(dict(pair=np.r_[ids,0,2,8],plate=np.r_[ids,9,10,11],
           line=np.r_[np.tile(np.arange(5),8),5,7,9],experiment='A',first='12',second='13',dose_a=0.,dose_b=1.))
    raw = rng.normal(75.,15.,(len(frame),2,3))
    grids = rng.normal(60.,9.,(len(ids),3,3))
    ref = np.ones(3)*80.
    def code(rows,x,y):
        return m.transfer(rows,x,y,ref)
    answers,counts = code(frame,raw,grids)
    np.testing.assert_array_equal(counts,[5,5,0])
    np.testing.assert_array_equal(answers[:,-1],0.)
    changed = frame.copy()
    flip = np.arange(0,len(frame),2)
    changed.loc[flip,['first','second','dose_a','dose_b']] = frame.loc[flip,['second','first','dose_b','dose_a']].values
    raw[flip] = raw[flip,::-1]
    grids[flip[flip<len(ids)]] = grids[flip[flip<len(ids)]].transpose(0,2,1)
    np.testing.assert_allclose(code(changed,raw,grids)[0],answers)
    raw[-2] = 0.
    np.testing.assert_allclose(code(changed,raw,grids)[0][:,0],answers[:,0])


def test_registry():
    prev = earlier()+m.prior.src.NAMES
    names,index,groups = m.prior.field(prev)
    new,pairs,contest = score.field(prev+m.NAMES)
    assert names==new[:len(names)] and len(names)==86227 and len(new)==90422
    assert new[-1]=='copula998' and not (pairs[:-1]==len(prev)+9).any()
    np.testing.assert_array_equal(index,pairs[:len(index)])
    for k,g in groups.items():
        np.testing.assert_array_equal(contest['992_'+k],g)
    assert len(contest)==64
    assert [len(contest[k]) for k in ('all','singles','controls','matched','new_matched')]==[90421,424,45,2775,45]


def test_gate_veto():
    checks = ('all','matched','midpoint992',*m.NAMES[:-1])
    panels = {site+'_'+view:dict(groups={k:dict(worst_deletion=.01,ci={'0.975':[.01,.5]}) for k in checks})
              for site in ('FF','FG') for view in ('date','single','multiple')}
    assert score.decide(panels)['date']['attribution']
    panels['FF_date']['groups']['all']['worst_deletion'] = 0.
    panels['FG_single']['groups']['margins998']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['single']['attribution']


def test_study_988_winner_has_distinct_name_from_988_individual():
    labels = earlier()+m.prior.src.NAMES+m.NAMES
    names,_,_ = score.field(labels)
    assert 'previous988' in names and 'winner988' not in names
    key = score.prior_winners(np.arange(20))
    assert key['winner988']==3 and 'previous988' not in key
    assert len(key)==11
