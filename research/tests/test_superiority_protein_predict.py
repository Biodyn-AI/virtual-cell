from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein_predict import readings


def test_named_assays_reorder_and_reject_duplicate_ids(tmp_path):
    p=tmp_path/'input.tsv'
    p.write_text('tissue\tsample_id\tb\ta\nLung\ti\t1\t2\n')
    names,tissue,x=readings(p,['a','b'])
    assert names==['i'] and list(tissue)==['Lung']
    np.testing.assert_array_equal(x,[[2,1]])
    p.write_text('sample_id\ttissue\ta\tb\nx\tl\t1\t2\nx\tl\t1\t2\n')
    with pytest.raises(ValueError):readings(p,['a','b'])
