from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_trplet_score import aligned, rank_summary


def test_reorders_to_the_exact_id_and_gene_panel():
    x=np.arange(12).reshape(3,4)
    np.testing.assert_array_equal(aligned(x,['c','a','b'],['X','W','Z','Y'],['a','b'],['Y','X']),
                                  [[7,4],[11,8]])
    with pytest.raises(ValueError):aligned(x,['c','a','c'],['X','W','Z','Y'],['a'],['X'])


def test_pooled_specificity_ignores_gene_levels_and_handles_a_static_method():
    y=np.array([[10.,0.],[8.,2.],[12.,-1.]])
    assert rank_summary(y,y)['specificity']==pytest.approx(1)
    assert rank_summary(y,np.tile(y.mean(0),(3,1)))['specificity']==0


def test_resampled_rival_metric_includes_every_other_forecast():
    from organoid_trplet_score import resampled_patient_gains
    x=np.arange(18,dtype=float).reshape(6,3)
    pred={'model':x.copy(),'trplet':x+2,'strong':x+.5}
    rep=resampled_patient_gains(x,pred,'model',10)
    np.testing.assert_allclose(rep['mae_against_strongest'],[.5,.5,.5])
    np.testing.assert_allclose(rep['mae_against_comparator'],[2.,2.,2.])


def test_chromosome_bootstrap_reselects_the_best_matched_rival():
    from organoid_trplet_score import chromosome_gains
    y = np.array([[1., 1., 1., 1.], [2., 2., 2., 2.]])
    forecasts = {'candidate': y, 'near': y + 1, 'far': y + 3}
    out = chromosome_gains(y, forecasts, ['1', '1', '2', 'unmapped'],
                           ['candidate'], draws=25)
    assert out['genes'] == 3 and out['chromosomes'] == 2
    np.testing.assert_allclose(out['methods']['candidate']['mae'], [1., 1., 1.])
    np.testing.assert_allclose(out['methods']['candidate']['direction'], [0., 0., 0.])


def test_targetwise_improvement_keeps_exact_ties_and_corrects_across_genes():
    from organoid_trplet_score import targetwise_gain
    y = np.zeros((12, 3))
    median = np.ones_like(y)
    forecast = np.tile([0., 1., 2.], (12, 1))
    stats = targetwise_gain(y, forecast, median)
    assert stats['lower_mean_error'] == 1
    assert stats['higher_mean_error'] == 1
    assert stats['tied_mean_error'] == 1
    assert stats['sign_test_fdr_5pct_lower'] == 1
    assert stats['sign_test_fdr_5pct_higher'] == 1
