from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_recipient_calibration import read_outcome_rows, stack_weights, center_slope


def test_extract_by_id_returns_only_the_requested_rows_from_compressed_archive(tmp_path):
    p = tmp_path/'screen.npz'
    np.savez_compressed(p,model=['B','C','A','D'],gene_effect=np.arange(20).reshape(4,5))
    np.testing.assert_array_equal(read_outcome_rows(p,['A','B']), [[10,11,12,13,14],[0,1,2,3,4]])
    with pytest.raises(ValueError):
        read_outcome_rows(p,['A','A'])


def test_stack_places_weight_on_an_exact_forecast_and_ignores_missing_truth():
    actual = np.arange(12,dtype=float).reshape(3,4)
    forecast = np.stack([actual+1,actual.copy(),actual-2])
    actual[0,0] = np.nan
    w = stack_weights(forecast,actual)
    assert np.all(w>=0) and sum(w)==pytest.approx(1)
    np.testing.assert_allclose(np.tensordot(w,forecast,axes=(0,0))[1:],actual[1:],atol=2e-6)


def test_transfer_calibration_is_invariant_to_a_constant_added_to_source_predictions():
    p=np.arange(18,dtype=float).reshape(6,3)
    actual=1+2*p;actual[1,2]=np.nan
    q=2+p[:2]
    np.testing.assert_allclose(center_slope(p,actual,q,10),center_slope(p+100,actual,q+100,10))


def test_weighted_within_tissue_specificity_reproduces_duplicated_donors_with_missing_genes():
    from organoid_genome_by_patient import moments
    from organoid_recipient_calibration_score import weighted_correlation
    a=np.array([[0.,2.],[1.,np.nan],[3.,5.],[4.,1.],[2.,8.]])
    b=np.array([[3.,5.],[3.,1.],[1.,2.],[5.,7.],[5.,3.]])
    tissue=np.array(['a','a','a','b','b'])
    w=np.array([[1,1,1,1,1],[0,2,1,2,1],[0,0,1,0,3]])
    actual=weighted_correlation(a,b,tissue,w)
    expected=[moments(np.repeat(a,ww,axis=0),np.repeat(b,ww,axis=0),np.repeat(tissue,ww)) for ww in w]
    np.testing.assert_allclose(actual,expected,atol=1e-10)
