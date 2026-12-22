import numpy as np
import pytest

from scripts import systems_egf_shortlist as sc


def test_exact_quota_including_constant_predictions_and_ties():
    x = np.array([[0.,3.,1.,3.,3.],[1.,1.,1.,1.,1.],[-5.,0.,-4.,2.,3.]])
    weights = sc.selection(x,2)
    np.testing.assert_allclose(weights,[[0,2/3,0,2/3,2/3],[.4]*5,[1,0,1,0,0]])
    for k in (0,6):
        with pytest.raises(ValueError):
            sc.selection(x,k)


def test_wrong_sign_misses_even_if_magnitude_is_correct():
    y = np.arange(1.,41.)
    p = np.stack((y,-y,np.zeros_like(y),y[::-1]))
    loss,weight,diagnostics = sc.block(y,p)
    np.testing.assert_allclose(loss.sum(0),[0,2,2,2,1.95])
    assert weight.sum()==2 and diagnostics['signed']==diagnostics['unsigned']==2
    assert diagnostics['chance']==.05


def test_fractional_truth_and_prediction_ties_multiply():
    y = np.ones(10)
    p = np.ones((1,10))
    p[0,0] = -1.
    loss,weight,diagnostics = sc.block(y,p)
    np.testing.assert_allclose(weight,.1)
    np.testing.assert_allclose(loss[:,0],[.1]+[.09]*9)
    assert diagnostics['signed']==pytest.approx(.09)


def test_method_groups_and_expected_random_reference():
    names,spec,g = sc.field()
    assert len(spec)==782 and len(names)==783
    assert len(g['field'])==715 and len(g['historical'])==376
    assert len(g['controls'])==176 and len(g['unrestricted'])==781
    assert len(g['own_pairs'])==66 and names[g['random'][0]]=='random_direction'
