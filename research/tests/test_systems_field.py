import numpy as np
import pytest

from vhcell.systems_comparison import compare, group_losses
from vhcell.systems_field import build_field, evaluate, losses


def trial():
    rng = np.random.default_rng(763)
    y = rng.normal(size=(11,3))
    y[0,1] = np.nan
    predictions = rng.normal(size=(4,11,3))
    return y,predictions,np.array(list('ACBBCACBABB'))


def test_chunks_match_explicit_predictions_and_reselection():
    y,p,c = trial()
    names,spec = build_field(['a','b','c','d'])
    assert len(spec)==4+3*6
    expected = [*p]
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            for w in (.25,.5,.75):
                expected.append(w*p[i]+(1-w)*p[j])
    expected = np.stack(expected)
    totals,counts = group_losses(y,expected,c,list('ABC'))
    got,sizes = losses(y,p,c,list('ABC'),spec,chunk=2)
    np.testing.assert_allclose(got,totals)
    np.testing.assert_array_equal(sizes,counts)
    rows = evaluate(totals[None],counts[None],names,spec,['b','a'],draws=1000,seed=8,chunk=5)
    field = [name for name,(i,j,w) in zip(names,spec) if 1 not in (i,j)]
    direct = compare(totals[None],counts[None],names,'b',
                     {'field':field, 'a':['a'], names[-1]:[names[-1]]},draws=1000,seed=8)
    for check in direct:
        actual = next(r for r in rows if r['model']=='b' and r['comparison']==check['comparison'])
        for key,v in check.items():
            if isinstance(v,str):
                assert actual[key]==v
            else:
                np.testing.assert_allclose(actual[key],v,rtol=1.e-10,atol=1.e-12)
    assert len(rows)==2*(len(spec)+1)


def test_pooled_studies_equal_weight_and_own_pairs_separate():
    names,spec = build_field(['good','weak'])
    y,p,c = trial()
    p = np.stack([np.nan_to_num(y),p[0]])
    t,n = losses(y,p,c,list('ABC'),spec)
    rows = evaluate(np.stack([t,t*3]), np.stack([n,n]),names,spec,['good'],draws=135,seed=4)
    d = {r['comparison']:r for r in rows}
    assert d['field']['winner']=='weak'
    assert d['field']['rivals']==1
    assert d['own_pairs']['rivals']==3
    assert d['field']['rival_loss']==pytest.approx(2*t[:,1].sum()/n.sum())
    assert d['field']['lower_pct_97_5']==pytest.approx(100.)


def test_invalid_predictions_and_collisions_are_rejected():
    with pytest.raises(ValueError):
        build_field(['a','a'])
    y,p,c = trial()
    _,spec = build_field(['a','b','c','d'])
    p[0,2,1] = np.inf
    with pytest.raises(ValueError):
        losses(y,p,c,list('ABC'),spec)


def test_a_chromosome_with_only_missing_values_contributes_no_resampling_unit():
    y,p,c = trial()
    y[c=='C'] = np.nan
    _,spec = build_field(['a','b','c','d'])
    t,n = losses(y,p,c,list('AB'),spec)
    take = c!='C'
    t2,n2 = losses(y[take],p[:,take],c[take],list('AB'),spec)
    np.testing.assert_array_equal(t,t2)
    np.testing.assert_array_equal(n,n2)
    with pytest.raises(ValueError):
        losses(y,p,c,list('A'),spec)
