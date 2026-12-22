from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_benary_single_cell import cell_groups, contrast, collapse


def test_barcode_order_and_negative_tags_cannot_change_pseudobulk():
    names=['20h','0h']
    indices,keep=cell_groups(['b','d','a','c','absent'],{'a':'ST1','b':'ST2','c':'ST2','d':'Doublet'},
                            {'ST1':'0h','ST2':'20h','Doublet':'doublet'},names)
    np.testing.assert_array_equal(keep,[0,2,3])
    np.testing.assert_array_equal(collapse(np.array([11,90,7,5,80])[keep],indices,2),[16,7])
    with pytest.raises(ValueError):
        cell_groups(['a','a'],{'a':'ST1'},{'ST1':'0h'},['0h'])


def test_biological_log_folds_are_averaged_per_collection_with_umi_gate():
    totals=[[20,40],[12,96]]
    normalized=[[10,20],[12,48]]
    outcome=contrast(totals,normalized,1,0)
    assert outcome['replicates']==pytest.approx([1.,2.])
    assert outcome['mean']==pytest.approx(1.5) and outcome['eligible']
    totals[1][0]=9
    assert not contrast(totals,normalized,1,0)['eligible']
