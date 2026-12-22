from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_pilot_retrieval import ranks


def test_ties_receive_random_tie_break_expectation():
    score=np.array([[[1.,1.,0.],[0.,1.,0.],[0.,0.,0.]]])
    rank,hit=ranks(score)
    np.testing.assert_allclose(rank,[[1.5,1.,2.]])
    np.testing.assert_allclose(hit,[[.5,1.,1./3.]])
