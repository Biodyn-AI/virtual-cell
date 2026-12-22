import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_independent_score import per_method, best_gap


def test_identical_forecast_handles_missing_measurements_singleton_tissues_and_rank_ties():
    true=np.array([[3.,0.,0.,1.],[2.,2.,-1.,np.nan],[10.,5.,3.,1.]])
    fitted=np.nan_to_num(true,nan=1.)
    result,donors=per_method(true,fitted,np.array(['A','A','B']),2)
    assert result['mean_patient_mae']==0 and np.all(donors==0)
    assert result['gene_centered_pearson']==pytest.approx(1.)
    assert result['tissue_gene_centered_pearson']==pytest.approx(1.)
    assert result['mean_patient_spearman']==pytest.approx(1.)
    assert result['mean_overlap']==2


def test_comparator_is_reselected_within_every_patient_bootstrap():
    losses={'project':np.array([.5,.5]),'left':np.array([0.,2.]),'right':np.array([2.,0.])}
    gap=best_gap(losses,'project',['left','right'],np.array([[0,0],[1,1],[0,1],[0,1]]))
    assert gap['point']==.5
    assert gap['interval']==[-.5,.5]
    assert gap['fraction_positive']==.5


def test_mae_gives_each_patient_equal_weight_when_observation_counts_differ():
    y=np.array([[0.,0.,0.,0.],[1.,np.nan,np.nan,np.nan]])
    estimates=np.ones((2,4))
    report,patients=per_method(y,estimates,np.array(['X','X']),1)
    np.testing.assert_array_equal(patients,[1.,0.])
    assert report['mean_patient_mae']==.5
