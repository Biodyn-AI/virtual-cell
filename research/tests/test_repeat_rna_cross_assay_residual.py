import numpy as np
import pytest

from repeat_rna_cross_assay_residual import correct, ranks


def test_each_assay_ranks_preserve_ties_and_remove_monotone_scale():
    x=np.array([[1.,-2.],[2.,-2.],[4.,5.]])
    np.testing.assert_array_equal(ranks(x),ranks(4*x+11))
    np.testing.assert_array_equal(ranks(x)[:,1],[.5,.5,1.])


def test_one_neighbor_corrects_in_units_of_the_receiving_fraction():
    x=np.array([[0.],[.5],[1.]])
    src=np.array([.25,.25,.25]);actual=np.array([.35,.25,.15])
    query=np.array([[.02],[.91]])
    base=np.array([.5,.5])
    expected=base+np.array([.05,-.05])*np.sqrt(.25/(.25*.75))
    np.testing.assert_allclose(correct(x,query,actual,src,base,neighbors=1,shrink=.5),expected)


def test_invalid_training_or_query_sizes_are_rejected():
    with pytest.raises(ValueError):
        correct(np.zeros((1,2)),np.zeros((2,2)),np.array([.6]),np.array([.5]),np.array([.5]),neighbors=1)


def test_equidistant_donors_at_boundary_contribute_equally():
    x=np.array([[-1.],[1.],[3.]])
    target=np.array([[0.]])
    y=np.array([.3,.7,.9])
    for order in ([0,1,2],[2,1,0]):
        assert correct(x[order],target,y[order],np.full(3,.5),np.array([.5]),
                       neighbors=1,shrink=1.)[0]==.5
