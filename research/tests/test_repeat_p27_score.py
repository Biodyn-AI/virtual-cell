import numpy as np
from scipy.stats import spearmanr
from repeat_p27_score import cell_weights, hierarchy, well_metrics


def test_repeated_physical_field_preserves_field_sizes_and_zeroes_absent_fields():
    rng=np.random.default_rng(99)
    w=cell_weights(np.array(['a','a','a','b','b']),400,rng)
    assert np.all(np.isin(w[:,:3].sum(1),[0,3,6]))
    assert np.all(np.isin(w[:,3:].sum(1),[0,2,4]))
    np.testing.assert_equal(w[:,:3].sum(1)//3 + w[:,3:].sum(1)//2,2)


def test_weighted_within_well_rho_agrees_with_scipy_and_constant_convention():
    y=np.array([1.,1.,2.,4.,5.]);v=np.column_stack(([5.,5.,4.,2.,2.],y,np.ones(5)))
    _,summary=well_metrics(y,v,np.array(['a']*5),np.random.default_rng(0),16)
    np.testing.assert_allclose(summary['spearman'],[spearmanr(y,v[:,0]).statistic,1,0])


def test_hierarchy_weights_lines_equally_even_with_different_plate_counts():
    rng=np.random.default_rng(2)
    groups=[('lineA',lambda n:np.full((n,1),.9)),('lineB',lambda n:np.full((n,1),.1)),('lineB',lambda n:np.full((n,1),.1))]
    out=hierarchy(groups,rng,True)
    np.testing.assert_allclose(out,.5)
