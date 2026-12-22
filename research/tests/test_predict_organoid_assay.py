from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_organoid_assay import read_query, group_contrast

def test_explicit_gene_order_and_unlogged_tpm():
    q=dict(tpm=np.array([[7.,3.,1.]]),genes=np.array(['C','A','B']),tissues=np.array(['Breast']))
    log,t=read_query(q,np.array(['B','A']))
    np.testing.assert_array_equal(log,[[1.,2.]])
    assert t.tolist()==['Breast']

def test_pooled_tissue_contrast_is_unambiguous():
    y=np.array([[0.,2.],[2.,4.],[5.,7.]])
    np.testing.assert_array_equal(group_contrast(y,np.array(['a','a','b']),'a','b'),[4.,4.])
    with pytest.raises(ValueError):group_contrast(y,np.array(['a','a','b']),'b','c')
