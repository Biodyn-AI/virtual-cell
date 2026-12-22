import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_pancrispr_landmark import align_query, sparse_prediction


def test_permuted_axis_fills_only_missing_pilot_and_returns_observed_mask():
    genes=np.array([str(i) for i in range(10)]);q=dict(pilot=genes[1:][::-1],fitness=np.array([np.arange(9)]),ids=np.array(['P']))
    ids,x,measured=align_query(q,genes,np.full(10,4));assert ids.tolist()==['P']; assert x[0,0]==4 and not measured[0,0] and measured.sum()==9
    assert x[0,9]==0
    with pytest.raises(ValueError):align_query({**q,'fitness':np.array([[np.nan]*9])},genes,np.full(10,4))
    with pytest.raises(ValueError):align_query({**q,'pilot':np.repeat('0',9)},genes,np.full(10,4))


def test_sparse_prediction_supports_different_numbers_of_features():
    q=np.array([[5.,2.,3.],[1.,2.,0.]],dtype='f4');idx=np.array([[0,1],[2,0]]);beta=np.array([[2.,3.],[1.,0.]],dtype='f4')
    np.testing.assert_array_equal(sparse_prediction(q,idx,beta),[[16,3],[8,0]])
