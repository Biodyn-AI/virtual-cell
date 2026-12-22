import numpy as np
import pytest
from repeat_turnover_transfer37_kumo_all import native_summary, historical_reference, combine


def test_native_summaries_retain_all_999_quantiles_and_native_row_order(tmp_path):
    grid=np.asfortranarray(np.random.default_rng(42).standard_normal((11,999)).astype('float32'))
    raw=tmp_path/'raw.npz'
    np.savez_compressed(raw,quantiles=grid,ids=np.arange(11),values=native_summary(grid))
    observed=combine([raw],np.arange(11))
    np.testing.assert_array_equal(observed[:,0],grid[:,499])
    np.testing.assert_array_equal(observed[:,1],grid.mean(1))
    with pytest.raises(AssertionError):combine([raw],np.arange(10,-1,-1))
    with pytest.raises(ValueError):native_summary(grid[:,:998])


def test_historical_kumo_reads_only_direct_functionals_and_verifies_ids(tmp_path):
    p=tmp_path/'prior.npz'
    np.savez_compressed(p,ids=['a','b','c'],anchors=['x'],names=['direct/quantile_average','residual/median','direct/median'],
                        values=[[.2,0.,.1],[.3,1.,.4],[.6,0.,.7]])
    actual=historical_reference(p,'peptide',np.asarray(['x']),np.asarray(['a','b']))
    np.testing.assert_equal(actual,[[.1,.2],[.4,.3]])
    with pytest.raises(AssertionError):historical_reference(p,'peptide',np.asarray(['y']),np.asarray(['a','b']))
