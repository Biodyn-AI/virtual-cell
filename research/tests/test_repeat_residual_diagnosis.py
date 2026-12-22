"""Synthetic diagnostics for the specimen-wide and centered error components."""
import numpy as np
import pytest

from scripts.repeat_residual_diagnosis import components, resolve, report_pair
from scripts.repeat_surface_score import GRID, WIDTHS


def test_constant_bias_and_balanced_residuals():
    y = np.ones((4,2),dtype=int)
    cdf = np.array(y[...,None] <= GRID[:-1],dtype=float)
    cdf[:,:,0] = .25
    overall,average,centered = components(cdf,y)
    np.testing.assert_allclose(average,.25**2*WIDTHS[0])
    np.testing.assert_array_equal(centered,0.)
    # Half are zero, half one, so the common probability is correct at the first threshold.
    cdf[:,:,0] = .5
    y[:2] = 0
    loss,shift,within = components(cdf,y)
    np.testing.assert_array_equal(shift,0.)
    np.testing.assert_allclose(within,.25*WIDTHS[0])
    np.testing.assert_allclose(loss,4*overall)


def test_weighted_rival_arithmetic_and_identification():
    bank = {'small':np.zeros(1),'large':np.ones(1)}
    weights = {'small+large':.67}
    assert resolve('small',bank,weights)==0
    assert resolve('small+large',bank,weights)==.5
    assert resolve('uk:small+large',bank,weights)==.67
    with pytest.raises(KeyError):
        resolve('uk:large+small',bank,weights)


def test_report_matches_total_and_uses_donor_means():
    rng = np.random.default_rng(900)
    pair = rng.random((7,2,2))
    changes = np.concatenate([pair.sum(1,keepdims=True),pair],axis=1)
    summary = report_pair(changes,['one','two'],seed=2)
    for k,j in [('total',0),('shift',1),('centered',2)]:
        assert summary['all'][k]['gain']==pytest.approx(changes[:,j].mean())
        assert summary['two'][k]['gain']==pytest.approx(changes[:,j,1].mean())
        assert len(summary['one'][k]['interval97_5'])==2
    changes[0,0,0]+=1
    with pytest.raises(AssertionError):
        report_pair(changes,['one','two'],seed=2)
