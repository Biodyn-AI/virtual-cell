import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multitask_joint import align, blocks, score_loss


def test_exact_two_identifiers_and_lineage_are_required():
    p={'models':['a','b','c'],'patients':['x','y','z'],'tissue':['A','B','C']}
    d={'models':['c','a','b'],'patients':['z','x','other'],'tissue':['C','A','B']}
    pi,di=align(p,d)
    assert list(pi)==[0,2] and list(di)==[1,0]
    d['tissue'][0]='X'
    with pytest.raises(ValueError,match='tissue'):
        align(p,d)


def test_pilot_partitions_and_missing_outcomes():
    x=np.arange(21).reshape(3,7)
    assert np.array_equal(blocks(x,5)['drug'],x[:,5:])
    assert np.array_equal(blocks(x,5)['both'],x)
    y=np.array([[1.,np.nan],[3.,5.]])
    assert np.allclose(score_loss(np.zeros((2,2)),y,np.array([1.,2.])),[1.,2.75])
