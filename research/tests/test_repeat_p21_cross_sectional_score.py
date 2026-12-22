import numpy as np
from scipy.stats import spearmanr
from repeat_p21_cross_sectional_score import setup_ranks,bootstrap_correlations
from repeat_p21_cross_sectional_score import verify_kumo


def test_archived_quantiles_reproduce_the_native_column_major_float32_mean_exactly():
    import pytest
    native=np.asfortranarray(np.random.default_rng(42).random((64,999)).astype(np.float32))
    archived=np.ascontiguousarray(native)
    expected=native.mean(axis=1)
    assert np.any(archived.mean(axis=1)!=expected)
    verify_kumo(archived,native[:,499],expected)
    altered=expected.copy();altered[0]=np.nextafter(altered[0],np.float32(0))
    with pytest.raises(AssertionError):
        verify_kumo(archived,native[:,499],altered)


def test_repeated_tied_cells_match_naive_spearman():
    y=np.array([0.,1.,1.,3.,5.]);v=np.column_stack(([4.,3.,3.,1.,0.],[1,1,1,1,1],[0.,3,1,4,0.]));counts=np.array([[2,1,0,1,1],[1,0,2,2,0]])
    actual=bootstrap_correlations(counts,setup_ranks(y),[setup_ranks(x) for x in v.T])
    for i,w in enumerate(counts):
        rows=np.repeat(np.arange(len(y)),w)
        for j in (0,2):np.testing.assert_allclose(actual[i,j],spearmanr(y[rows],v[rows,j]).statistic,atol=1e-14)
        assert actual[i,1]==0
