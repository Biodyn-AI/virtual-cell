import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rb_rna_network_match import fit_stock


def test_diagonal_calibration_solves_linear_stocks_and_respects_bounds():
    def evaluator(factors):
        return 1.+np.array([.25,.75])*(factors-1.)
    fitted,_,_=fit_stock(evaluator,np.ones(2),np.array([1.5,.1]))
    assert fitted==pytest.approx([3.,1/16])
    assert min(fitted)>=1/16 and max(fitted)<=16
