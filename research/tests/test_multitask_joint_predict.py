import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multitask_joint_predict import read_input


def test_separate_platform_coverage_and_namespace_alignment(tmp_path):
    p=tmp_path/'input.tsv'
    axes={'protein_pilots':['A','B'],'drug_pilots':[3,4]}
    p.write_text('sample_id\tCTRP:4\tCCLE:B\tCTRP:3\tCCLE:A\ns\t40\t2\t30\t1\n')
    ids,x=read_input(p,axes)
    assert ids==['s']
    np.testing.assert_array_equal(x, [[1,2,30,40]])
    p.write_text('sample_id\tCTRP:4\tCCLE:B\tCTRP:3\tCCLE:A\ns\t\t2\t30\t1\n')
    with pytest.raises(ValueError,match='CTRP'):
        read_input(p,axes)
