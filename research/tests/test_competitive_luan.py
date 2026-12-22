from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_axes_reorder_and_reject_ambiguous_names():
    from competitive_luan import index
    assert index(['X','A','B'], ['B','X']) == [2,0]
    with pytest.raises(ValueError):
        index(['X','X'], ['X'])
    with pytest.raises(ValueError):
        index(['X','A'], ['B'])


def test_downstream_correlation_masks_each_interventions_own_gene():
    from competitive_luan import downstream_correlation
    y = np.array([[10., 1., 2.], [1., 0., 3.]])
    pred = np.array([[-99., 1., 2.], [1., 100., 3.]])
    assert np.allclose(downstream_correlation(y, pred, ['A','B'], ['A','B','C']), 1.)


def test_real_and_constant_tie_adjusted_mwu_reproduce_scipy():
    from scipy.stats import mannwhitneyu
    from competitive_luan_de import real_mwu, constant_mwu
    rng=np.random.default_rng(21)
    counts=[11,14,17,20]
    groups=np.repeat(np.arange(4,dtype=np.int32),counts)
    values=rng.integers(0,4,(3,len(groups))).astype(np.float32)
    values[0]=0
    actual=real_mwu(values,groups)
    constant=np.array([[0.,0.,2.],[1.,1.,3.],[2.,2.,0.]],np.float32)
    predicted=constant_mwu(values[:,:counts[0]],constant,counts[1:])
    for gene in range(3):
        reference=values[gene,groups==0]
        for j in range(3):
            truth=mannwhitneyu(values[gene,groups==j+1].astype(float),reference.astype(float),method='asymptotic').pvalue
            synthetic=mannwhitneyu(np.full(counts[j+1],constant[j,gene],dtype=float),reference.astype(float),method='asymptotic').pvalue
            assert np.isclose(actual[j,gene],truth,rtol=1e-10)
            assert np.isclose(predicted[j,gene],synthetic,rtol=1e-10)


def test_tie_bounds_include_all_choices_for_a_partial_tied_group():
    from competitive_luan_ties import cutoff_bounds
    assert cutoff_bounds(np.array([True,False,True,False]),np.ones(4,bool),np.array([3.,2.,2.,1.]))==(.5,1.,2)
