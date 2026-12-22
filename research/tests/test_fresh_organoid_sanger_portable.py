import io
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_predict import read_landmarks


def test_tabular_input_reorders_genes_and_preserves_patient_order():
    ids,x=read_landmarks(io.StringIO('sample_id\tB\tA\ns2\t3\t-0.8\ns1\t1\t0.4\n'),['A','B'])
    assert ids==['s2','s1'];np.testing.assert_equal(x,[[-.8,3.],[.4,1.]])


@pytest.mark.parametrize('bad',['sample_id\tB\nfoo\t1\n','sample_id\tA\tA\nfoo\t1\t2\n','sample_id\tA\tB\nfoo\t1\tnan\n','sample_id\tA\tB\nfoo\t1\t2\nfoo\t3\t4\n'])
def test_missing_or_ambiguous_measurements_are_flagged(bad):
    with pytest.raises(ValueError):read_landmarks(io.StringIO(bad),['A','B'])
