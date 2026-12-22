"""Crossed-draw and field tests using invented growth records only."""
import numpy as np
import pandas as pd
from scripts import systems_growth_recovery_score as s


def roster():
    return pd.DataFrame(dict(pair=list('AAAABBC'),line=list('ababbaa'),date=[1,1,1,2,2,2,1]))


def test_weights():
    r = roster()
    tags,w = s.omissions(r,'date')
    np.testing.assert_allclose(w[0],[1/12]*4+[1/6]*2+[1/3])
    np.testing.assert_allclose(w[tags.index('date=1')],[0,0,0,.5,.25,.25,0])
    draws = np.vstack(list(s.draws(r,'date',64)))
    np.testing.assert_allclose(draws.sum(axis=1),1.,atol=2.e-7)
    assert 20<len(draws)<=64


def test_mixed_winners():
    rng = np.random.default_rng(42)
    p = rng.normal(size=(8,6))
    y = rng.normal(size=8)
    w = rng.uniform(size=(30,8))
    w /= w.sum(axis=1,keepdims=True)
    names,ix = s.mix(list('abcdef'))
    assert len(names)==16 and names[5]=='a+b' and names[-1]=='f'
    fields = {'all':np.arange(15),'singles':np.arange(5),'one':np.array([3])}
    points,best,winners = s.evaluate(p,y,w,ix,fields,width=4)
    reference = np.array([w@abs(p[:,pair].mean(1)-y) for pair in ix])
    np.testing.assert_allclose(points,reference[:,0])
    for column,ids in enumerate(fields.values()):
        np.testing.assert_allclose(best[:,column],reference[ids].min(axis=0))
        np.testing.assert_array_equal(winners[:,column],ids[reference[ids].argmin(axis=0)])


def test_field_counts():
    _,ix = s.mix([str(i) for i in range(245)])
    groups = s.groups(ix)
    assert [len(v) for v in groups.values()]==[29890,244,28920,28680]
    assert 239 not in ix[groups['original466']]
