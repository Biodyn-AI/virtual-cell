from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_yale_guide_reference import guide_frequencies,single_calls


def test_frequencies_include_cells_missing_from_guide_table():
    counts=csr_matrix([[0,2],[1,2],[1,0]])
    assert guide_frequencies(counts,5)==[{0:3,1:2},{0:3,2:2}]


def test_two_positive_features_are_excluded_and_disabled_features_never_call():
    counts=csr_matrix([[8,1,6],[1,8,2],[8,8,1],[0,2,9]])
    calls=single_calls(counts,['A_GRNA1','negCONTROL_GRNA1','B_GRNA1'],[6,6,np.inf])
    assert calls=={0:'A',1:'NT'}
