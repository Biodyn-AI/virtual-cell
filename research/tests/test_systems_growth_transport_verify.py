"""Independent enumeration and identity-sensitive replay fixtures."""
import numpy as np
import pytest

from scripts import systems_growth_transport_verify as check
from scripts import systems_growth_transport_test as score


def test_selections():
    rng = np.random.default_rng(10)
    labels = [str(i) for i in range(255)]
    names,edges = score.old.mix(labels)
    keys,members = check.v.field(labels)
    assert names==keys
    groups = check.fields(members)
    for group,ids in zip(groups,score.fields(edges).values(),strict=True):
        np.testing.assert_array_equal(group,ids)
    p = rng.normal(size=(8,len(labels)))
    y = rng.normal(size=8)
    w = rng.uniform(size=(12,len(y)))
    w /= w.sum(1,keepdims=True)
    pair = np.array(list('aaabbccc'))
    w[0] = np.array([1/9]*3+[1/6]*2+[1/9]*3)
    point,best,winners = score.old.evaluate(p,y,w,edges,score.fields(edges))
    recovered,contrast = check.reselect(pair,y,p,w,members,groups,winners)
    np.testing.assert_allclose(recovered,point,atol=1.e-12)
    np.testing.assert_allclose(contrast,best-(w@abs(p[:,-1]-y))[:,None],atol=1.e-12)
    winners[0,0] = len(members)-1
    with pytest.raises(AssertionError):
        check.reselect(pair,y,p,w,members,groups,winners)


def test_training_mass():
    p = np.array([0.,.5,1.,.5])
    adjusted = check.mass(np.full(4,.25),p,np.array(['FF','FF','FG','FG']))
    np.testing.assert_allclose(adjusted,[.1,.4,.4,.1])
    with pytest.raises(ValueError):
        check.mass(np.full(4,.25),p+1,np.array(['FF','FF','FG','FG']))
