"""Oracle uses a complete sort, explicit tie probabilities and exhaustive draws."""
from itertools import product

import numpy as np
import pytest

from vhcell import systems_redistribution_priority as ranking
from vhcell.systems_field import build_field


def allocate(row,k):
    cut = sorted(abs(row),reverse=True)[k-1]
    less = sum(abs(v)>cut for v in row)
    equal = sum(abs(v)==cut for v in row)
    return np.array([0. if v==0 or abs(v)<cut else 1. if abs(v)>cut else (k-less)/equal
                     for v in row])


def oracle(target,pred,k):
    return sum(a*b for a,b,y,p in zip(allocate(target,k),allocate(pred,k),target,pred,strict=True)
               if np.sign(y)==np.sign(p))


@pytest.mark.parametrize('n',[1,3,20,21,80,407])
def test_signed_retrieval_against_full_sorts_and_permutation(n):
    rng = np.random.default_rng(42)
    y = rng.integers(-4,5,n).astype(float)
    p = np.vstack([np.zeros(n),y,-y,rng.integers(-8,9,(4,n)),rng.normal(size=n)])
    k = (n+19)//20
    labels,spec = build_field(list('abcdefgh'))
    truth = [oracle(y,w*p[i]+(1-w)*p[j],k) for i,j,w in spec]
    assert len(truth)==len(labels)
    for order in [np.arange(n),rng.permutation(n)]:
        scores = ranking.matches(y[order],p[:,order],np.array(spec))
        np.testing.assert_allclose(scores,truth,atol=2.e-12)
        assert scores[0]==scores[2]==0.


def test_score_zero_and_fractional_ties():
    spec = np.array([(0,0,1.)])
    for y,p,expected in [([1.,-1.],[2.,-2.],.5),([0.,0.],[1.,2.],0.),
                          ([1.,0.],[-1.,0.],0.),([2.,1.],[0.,0.],0.)]:
        score = ranking.matches(np.array(y),np.array([p]),spec)
        np.testing.assert_allclose(score,[expected])


def test_chromosome_quotas_and_omissions_are_separate():
    rng = np.random.default_rng(7)
    y = rng.normal(size=(64,3))
    chrom = np.repeat(['Y','1','X'],[8,35,21])
    ref = y[:,::-1]
    names,spec = build_field(['one','two'])
    p = np.stack((y,-y))
    order,quota,counts = ranking.panel(y,ref,p,chrom,spec)
    assert list(order)==['1','X','Y'] and list(quota)==[2,2,1]
    assert counts.shape==(3,3,len(names)+1)
    np.testing.assert_allclose(counts[:,:,0],np.tile(quota,(3,1)))
    np.testing.assert_allclose(counts[:,:,1],0.)
    for i,c in enumerate(order):
        for j in range(3):
            assert counts[j,i,-1]==oracle(y[chrom==c,j],ref[chrom==c,j],quota[i])


def test_reselection_with_ties_against_enumeration():
    names = ['nominee','other','combination','reference']
    scores = np.array([[1.,0.,1.,0.],[1.,2.,0.,1.],[0.,0.,.5,1.]])
    n = np.array([1.,2.,1.])
    w = np.array([np.bincount(j,minlength=3) for j in product(range(3),repeat=3)])
    indices = np.array([1,2])
    report = ranking.comparison(scores,n,w,names,0,indices,chunk=1)
    gains = []
    for row in w:
        ratios = [sum(row*s)*100./sum(row*n) for s in scores.T]
        gains.append(ratios[0]-max(ratios[1:3]))
    assert report['gain_pp']==0.
    assert report['best']=='other'
    np.testing.assert_allclose(report['ci95'],np.percentile(gains,[2.5,97.5]))
    np.testing.assert_allclose(report['ci9975'],np.percentile(gains,[.125,99.875]))
    for k in range(3):
        keep = np.arange(3)!=k
        hit = 100.*scores[keep].sum(0)/n[keep].sum()
        assert np.isclose(report['omissions_pp'][k],hit[0]-max(hit[1:3]))
    assert list(ranking.ranks([.1,.4,.4,.25]))==[4,1,1,3]


def test_refuse_nonfinite_and_bad_specs():
    y = np.array([1.,0.])
    pred = np.array([y])
    spec = np.array([(0,0,1.)])
    for args in [(y,np.full_like(pred,np.inf),spec),(y,pred,np.array([(0,1,.5)])),
                 (y,pred,np.array([(0,0,-1.)])),(y,pred.T,spec)]:
        with pytest.raises(ValueError):
            ranking.matches(*args)


def test_dominance_reductions_equal_unpruned_maxima():
    rng = np.random.default_rng(42)
    scores = rng.integers(0,8,size=(9,350)).astype(float)
    scores[:,10] = 6.
    w = rng.integers(0,5,size=(20,9)).astype(float)
    np.testing.assert_array_equal(ranking.best_draws(scores,w,17),(w@scores).max(1))


def test_full_rosters_and_fixed_nominees():
    from scripts import systems_redistribution_priority as run
    for kind,count,baseline,n in [('conditional',57526,925,2),('control',47972,210,3)]:
        names,spec,groups = run.competition(kind)
        assert len(names)==len(spec)==count and len(groups)==n
        for label,fields in groups.items():
            idx = names.index(label)
            assert len(fields['unrestricted'])==count-1 and idx not in fields['unrestricted']
            assert len(fields['baseline'])==baseline and idx not in fields['baseline']
            assert names[fields['null'][0]]=='688.zero' and list(fields['measurement'])==[count]
            assert all(idx not in spec[j][:2] for j in fields['field'])
    with pytest.raises(ValueError):
        run.competition('wrong')
