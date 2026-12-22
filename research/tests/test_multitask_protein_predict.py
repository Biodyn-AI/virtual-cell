import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multitask_protein_predict import read_pilots


def test_pilot_file_reorders_accessions_and_checks_coverage(tmp_path):
    path=tmp_path/'new.tsv'
    path.write_text('sample_id\ttissue\tB\tA\ns1\tLung\t2\t1\n')
    ids, tissues, x=read_pilots(path,['A','B'])
    assert ids==['s1'] and tissues.tolist()==['Lung']
    np.testing.assert_array_equal(x, [[1,2]])
    path.write_text('sample_id\ttissue\tB\tA\ns1\tLung\t\t1\n')
    with pytest.raises(ValueError,match='90%'):
        read_pilots(path,['A','B'])
