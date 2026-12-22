"""Numerical identities for recurrent citrate labeling and bounded movement."""
from itertools import combinations
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scripts import systems_citrate_transport as m
from scripts import systems_citrate_transport_score as score


def test_return_table_by_subset_enumeration():
    for random_loss in (False,True):
        operator = m.return_table(random_loss)
        assert operator.shape==(5,3,5)
        for b in range(5):
            for a in range(3):
                labels = [1]*b+[0]*(4-b)+[1]*a+[0]*(2-a)
                survivors = list(combinations(range(6 if random_loss else 4),4 if random_loss else 2))
                counts = [sum(labels[k] for k in subset)+(0 if random_loss else a) for subset in survivors]
                np.testing.assert_allclose(operator[b,a],np.bincount(counts,minlength=5)/len(survivors))


def test_recurrence_zero_constraint_and_distinct_passes():
    rng = np.random.default_rng(939)
    b = rng.dirichlet(np.ones(5),11)
    shape = rng.dirichlet(np.ones(2),11)
    zero = b[:,0]*rng.uniform(.4,.99,len(b))
    profiles = []
    for mode in ('full','once','open','uniform'):
        q,t,f = m.solve(b,shape,zero,mode)
        assert q.shape==(len(zero),6) and np.all(q>=0.)
        np.testing.assert_allclose((1-t)*f[:,0],zero,atol=1.e-13)
        for i in range(len(b)):
            a = np.r_[1.-t[i],t[i]*shape[i]]
            op = np.einsum('bac,a->bc',m.return_table(mode=='uniform'),a)
            expected = b[i]
            for _ in range(dict(open=0,once=1).get(mode,60)):
                expected = .5*(b[i]+expected@op)
            np.testing.assert_allclose(expected,f[i],atol=1.e-13)
            np.testing.assert_allclose(np.convolve(f[i],a),np.r_[zero[i],(1-zero[i])*q[i]],atol=1.e-13)
        profiles.append(q)
    assert all(abs(q-profiles[0]).max()>1.e-5 for q in profiles[1:])
    with pytest.raises(ValueError):
        m.solve(b,shape,np.ones(len(b)),mode='full')


def test_movement_preserves_budget_and_joint_order():
    rng = np.random.default_rng(12)
    start,tumor,paired = rng.dirichlet(np.ones(6),(3,21))
    z = m.movements(start,tumor,paired)
    assert z.shape==(21,6,12)
    np.testing.assert_allclose(z.sum(1),0.,atol=1.e-14)
    np.testing.assert_allclose(start+z.sum(2),.5*(tumor+paired),atol=1.e-14)
    controls = np.array([int(i) for i in '000111000000'])
    delta = z@controls
    assert np.min(start+delta)>=-1.e-14
    assert (delta@np.arange(6)).min()>=-1.e-14
    for _ in range(80):
        q = start+z@rng.uniform(size=12)
        assert q.min()>=-1.e-14 and abs(q.sum(1)-1.).max()<1.e-14


def test_boundaries_and_interior_against_scalar_minimum():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(9,6,1))
    w = rng.dirichlet(np.ones(9))
    for scale in [-1.,.45,3.]:
        y = scale*x[:,:,0]
        b,gap = m.accept(x,y,w)
        def risk(v):
            return w@np.hypot(x[:,:,0]*v-y,.1).sum(1)+.5*v*v
        expected = minimize_scalar(risk,bounds=(0,1),method='bounded',options={'xatol':1.e-14})
        assert gap<1.e-6 and abs(expected.x-b[0])<1.e-7


def test_fold_and_roster():
    rng = np.random.default_rng(939)
    d = np.arange(16)//2
    mass = rng.uniform(.03,.25,len(d))
    nested = mass[:,None,None]*rng.dirichlet(np.ones(6),(len(d),6))
    outer = nested.copy()
    y = mass[:,None]*rng.dirichlet(np.ones(6),len(d))
    context = {k:tuple(rng.dirichlet(np.ones(6),(2,len(d)))) for k in m.PHYSICAL}
    held = d==0
    nested[held] = np.nan
    args = (held,d,nested,outer,y,context)
    with pytest.raises(ValueError):
        m.fit(*args)
    y[held] = np.nan
    pred,anchor,b,gap = m.fit(*args)
    assert pred.shape==(8,2,6) and pred.min()>=0 and b.shape==(7,12)
    assert b.min()>=0 and b.max()<=1 and gap<1.e-6
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    outer[~held] = np.nan
    np.testing.assert_equal(pred,m.fit(*args)[0])
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert len(score.REFERENCES)==7 and score.REFERENCES[-1]=='context934'
    assert all(m.NAMES[-1] not in labels[i].replace('transport939/','') for i in group['eligible'])
    assert loss.shape==(8,len(labels)) and labels[-1]==m.NAMES[-1]


def test_empirical_proxy_profiles_and_missing_detections():
    rng = np.random.default_rng(116)
    def packet():
        parts = [rng.dirichlet(np.ones(width),8) for width in (4,5,6,4,5,6)]
        return np.column_stack([*parts[:2],rng.uniform(.55,.95,8),*parts[2:]])
    visible,ref = packet(),packet()
    # Hide both five-carbon inputs and remove two-carbon positive support.
    for arr in (visible,ref):
        for start,width in [(0,4),(10,6),(16,4),(25,6)]:
            arr[0,start:start+width] = np.eye(width)[0]
    known = rng.dirichlet(np.ones(6),8)*(1.-ref[:,9:10])
    profiles,roots = m.contexts(np.column_stack([visible,visible-ref,known]),[],31)
    assert roots.shape==(len(m.PHYSICAL),2,len(ref)) and roots.min()>=0 and roots.max()<=1
    for q,r in profiles.values():
        np.testing.assert_allclose(q.sum(1),1.,atol=1.e-13)
        np.testing.assert_allclose(r.sum(1),1.,atol=1.e-13)
        assert np.min([q,r])>=0
    np.testing.assert_allclose(profiles['full'][0][0],profiles['no_product'][0][0])
    assert abs(profiles['full'][0]-profiles['no_product'][0]).max()>1.e-5
