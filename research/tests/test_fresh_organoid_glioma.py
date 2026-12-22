import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma import pool_counts


def test_patient_totals_are_a_sum_of_original_umis():
    matrix = csr_matrix([[1,0,2],[0,2,1],[9,0,0],[0,8,2]])
    out = pool_counts(matrix, np.array([1,0,1,1]), np.array([1,0,1,0],bool), 2)
    np.testing.assert_array_equal(out, [[0,0,0],[10,0,2]])
    with pytest.raises(ValueError):
        pool_counts(matrix/2, np.array([1,0,1,1]), np.ones(4,bool), 2)


def test_merge_preserves_all_profile_rows_and_requires_identical_gene_order():
    from fresh_organoid_glioma import append_cultures
    genes=np.array(['A','B']); body=dict(genes=genes,ids=np.array(['culture_G1']),tpm=np.array([[5.,9.]]))
    ids,profiles=append_cultures(genes,['neoplastic_G1','all_G1'],[[1.,2.],[3.,4.]],body)
    assert ids==['neoplastic_G1','all_G1','culture_G1']
    np.testing.assert_array_equal(profiles,[[1.,2.],[3.,4.],[5.,9.]])
    with pytest.raises(ValueError):
        append_cultures(genes,['neoplastic_G1'],[[1.,2.]],dict(body,genes=genes[::-1]))
