from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_yale_replication import call_guides,panel


def test_controls_and_targets_use_identical_guide_threshold_and_within_lane_barcodes():
    raw=csr_matrix([[8,2,0],[0,0,5],[2,2,0],[4,0,0],[1,8,1],[9,0,0]])
    out=call_guides(raw,['a','b','c','d','e','f'],['A_GRNA1','SUV420H1_GRNA2','negCONTROL_GRNA1'],['e-1','a-1','b-1','c-1','d-1'])
    assert out=={0:'KMT5B',1:'A',2:'NT'}


def test_panel_drops_all_designed_genes_and_ambiguous_names():
    include,columns=panel(['Y','KMT5B','A','X','AMB','SUV420H1'],['AMB','KMT5B','Y','X','A','AMB','SUV420H1'],['SUV420H1_GRNA2','A_GRNA1','negCONTROL_GRNA1'])
    assert include==['Y','X']
    np.testing.assert_array_equal(columns,[2,3])
