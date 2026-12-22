import itertools

import numpy as np
import pytest
from scripts import systems_division_paths as model


def test_order_distinguishes_which_move_came_first():
    # A contraction followed by travel and the reverse have identical totals.
    dx = np.array([[[1.,-1.,0.,0.],[1.,0.,0.,2.]]])
    early = model.summary(dx)
    late = model.summary(dx[:,::-1])
    np.testing.assert_array_equal(early[:,:8],late[:,:8])
    np.testing.assert_array_equal(early[:,8:],-late[:,8:])
    assert early[0,12] == -2
    np.testing.assert_array_equal(model.summary(dx,False),model.summary(dx[:,::-1],False))


@pytest.mark.parametrize('signed',[False,True])
def test_integral_matches_direct_enumeration(signed):
    x = np.random.default_rng(128).normal(size=(5,16,4))
    x[:,:5] = 0
    expected = []
    for a,b in itertools.combinations(range(4),2):
        expected.append(sum(x[:,i,a]*x[:,j,b]+(-1 if signed else 1)*x[:,i,b]*x[:,j,a]
                            for i,j in itertools.combinations(range(16),2)))
    np.testing.assert_allclose(model.summary(x,signed)[:,8:],np.array(expected).T,atol=1.e-12)


def test_no_padding_information_or_sign_flip():
    seq = np.zeros((1,17,4))
    mask = np.arange(17)[None,:]<5
    seq[0,4,0] = 1
    seq[0,0,2] = 2
    seq[0,5:] = 90
    z = model.increments(seq,mask)
    np.testing.assert_equal(z[0,:12],0)
    np.testing.assert_equal(z[0,-4],[1,-1,0,0])
    np.testing.assert_equal(z[0,-1],[1,0,0,2])
    mask[0,6] = True
    with pytest.raises(ValueError):
        model.increments(seq,mask)


def test_early_native_clock_and_interruptions():
    np.testing.assert_equal(model.early(np.array([-1,0,1,2,3]),'Clemson20'),[0,0,1,1,0])
    np.testing.assert_equal(model.early(np.array([-1,0,1,2,3]),'Granada'),[0,0,1,0,0])
    np.testing.assert_allclose(model.compose(.4,.2),.52)
