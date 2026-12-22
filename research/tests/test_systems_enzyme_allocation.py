"""Analytic and combinatorial tests for metabolic assembly allocation."""
from itertools import product
import numpy as np
import pytest
from vhcell.systems_enzyme_allocation import (
    alternatives, topology, allocate, bottlenecks, stocks, capacities, copy_support,
)


def test_rules_duplicate_absorption_and_exact_boolean_equivalence():
    nested = ('and',(('or',('A','B')),('or',('A','C'))))
    rule = ('or',(nested,'A',('and',('A','D'))))
    options = alternatives(rule)
    assert set(options)=={frozenset(['A']),frozenset(['B','C'])}
    for bits in product([False,True],repeat=4):
        a,b,c,d = bits
        names = {k for k,on in zip('ABCD',bits,strict=True) if on}
        assert any(z<=names for z in options)==(((a or b) and (a or c)) or a or (a and d))
    with pytest.raises(ValueError):
        alternatives(('unknown',('A','B')))


def test_minimal_set_built_once_and_capacity_is_not_flux():
    pair = ('and',('A','B'))
    rules = [pair,('or',(pair,'C')),None,'D',('and',('B','A'))]
    graph = topology(rules,{'A':0,'B':1,'C':2},3)
    assert graph.incidence.shape==(3,2)
    assert graph.supply.shape==(5,2)
    amounts = np.array([[1.,1.,1.],[2.,3.,5.]])
    joint,independent = stocks(graph,amounts)
    np.testing.assert_array_equal(joint,independent)
    observed = capacities(graph,joint)
    np.testing.assert_allclose(observed[0],[0.,0.,np.nan,np.nan,0.],equal_nan=True)
    np.testing.assert_allclose(observed[1],[1.,np.log2(3.5),np.nan,np.nan,1.],equal_nan=True)


def test_multiwave_and_certificate():
    # A supplies complexes 0 and 1, B supplies 1 and 2, C supplies 2 and 3.
    a = np.array([[1.,1.,0.,0.],[0.,1.,1.,0.],[0.,0.,1.,1.]])
    stock = np.array([4.,9.,12.])
    equal = allocate(a,stock,np.ones(4))
    np.testing.assert_allclose(equal,[2.,2.,6.,6.])
    assert bottlenecks(a,stock,equal,np.ones(4))
    assert not bottlenecks(a,stock,equal*.5,np.ones(4))
    assert not bottlenecks(a,stock,np.array([1.,3.,6.,6.]),np.ones(4))
    assert not bottlenecks(a,stock,equal+1.,np.ones(4))


def test_shared_subunit_bound_and_scaling():
    a = np.array([[1.,1.],[1.,0.],[0.,1.]])
    b = np.array([10.,4.,8.])
    w = np.array([4.,8.])
    z = allocate(a,b,w)
    np.testing.assert_allclose(z,[10/3,20/3])
    np.testing.assert_allclose(allocate(a,b*100,w*100),100*z)
    np.testing.assert_allclose(allocate(a,b,np.ones(2)),[4.,6.])
    assert bottlenecks(a,b,z,w)
    for bad in (0.,-1.,np.nan):
        with pytest.raises(ValueError):
            allocate(a,b*bad,w)


def test_copy_support_whole_connected_component():
    rules = [('and',('A','B')),('and',('A','C')),'D',('or',('B','D'))]
    g = topology(rules,dict(A=0,B=1,C=2,D=3),4)
    present = np.array([1.,2.,np.nan,9.])
    good,mask = copy_support(g,present)
    assert good.sum()==1
    np.testing.assert_array_equal(mask,[False,False,True,False])
    present[2] = 4.
    assert copy_support(g,present)[1].all()


def test_no_overspend_and_permutation():
    rng = np.random.default_rng(728)
    for _ in range(20):
        matrix = (rng.uniform(size=(9,7))>.55).astype(float)
        matrix[np.arange(7),np.arange(7)] = 1.
        matrix[:,0] = 1.
        amount = rng.lognormal(size=9)
        scale = np.min(np.where(matrix,amount[:,None],np.inf),axis=0)
        x = allocate(matrix,amount,scale)
        assert np.all(matrix@x<=amount+1.e-10) and np.all(x>0.)
        assert bottlenecks(matrix,amount,x,scale)
        order = rng.permutation(7)
        np.testing.assert_allclose(allocate(matrix[:,order],amount,scale[order]),x[order])
