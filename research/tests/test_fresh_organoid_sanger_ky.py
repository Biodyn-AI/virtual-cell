import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_ky import select_received, restricted_read


def test_selects_one_patient_only_and_blocks_all_original_forest_relatives():
    records=[dict(cell='C2',sp='P1',sid='SIDM2',excluded=''),dict(cell='C1',sp='P1',sid='SIDM1',excluded=''),dict(cell='C3',sp='P2',sid='SIDM3',excluded='19Q4'),dict(cell='C4',sp='P3',sid='SIDM4',excluded='')]
    assert [z['cell'] for z in select_received(records)]==['C1','C4']


def test_held_nonlandmark_text_never_enters_number_parser():
    rows=iter(['gene\thist\theld\n','P\t1\t2\n','Y\t-3\tFORBIDDEN\n','U\t4\tFORBIDDEN\n'])
    inputs=restricted_read(rows,['hist'],['held'],{'P'})
    assert inputs[0]==['P','Y','U'];np.testing.assert_equal(inputs[1],[[1,-3,4]])
    assert inputs[2]==['P'];np.testing.assert_equal(inputs[3],[[2]])
