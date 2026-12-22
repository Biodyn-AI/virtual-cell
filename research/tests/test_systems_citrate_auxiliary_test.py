import numpy as np
import pytest
from scripts import systems_citrate_auxiliary_test as judge


def test_weights_against_absolute_error_after_mixing():
    # Complementary forecast errors can cancel exactly before scoring.
    old = ['old']
    new = ['x','ridge','rbf','trees','y']
    loss = np.ones((3,6,6))
    loss[:,1:] = -1.
    loss[:,:,3:] *= -1.
    d = np.array([4,4,0])
    names,values,groups = judge.extend(d,old,new,loss)
    assert len(names)==50 and len(groups['controls'])==22
    assert len(groups['conventional'])==12 and len(groups['eligible'])==34
    assert names[-1]=='y'
    for k,target in [(25,1.5),(50,0.),(75,1.5)]:
        np.testing.assert_array_equal(values[:,names.index('mix%d(old | x)'%k)],target)
    assert all('y' not in names[i] for i in groups['eligible'])
    assert all('x' not in names[i] for i in groups['conventional'] if not names[i].startswith('mix'))
    with pytest.raises(ValueError):
        judge.extend(d,['x'],new,loss)


def test_unit_weight_with_unequal_tumors():
    rng = np.random.default_rng(887)
    errors = rng.normal(size=(5,7,6))
    d = np.array([2,2,1,1,1])
    names,values,groups = judge.extend(d,['original','older'],['a','b','c','d','e'],errors)
    for k in ['a','b','e']:
        j = names.index(k)
        col = ['original','older','a','b','c','d','e'].index(k)
        actual = np.abs(errors[:,col]).sum(1)/2.
        np.testing.assert_allclose(values[:,j],[actual[2:].mean(),actual[:2].mean()])
    assert len(groups['own'])==18
    assert set(groups['own'])|set(groups['eligible'])==set(range(len(names)-1))
