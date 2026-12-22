from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_benary_independent_counts import contrast_curves, size_factors


def test_size_factors_use_common_nonzero_rows_and_median_in_log_space():
    factors,n=size_factors(np.array([[1,2],[3,6],[0,500]]))
    assert n==2 and factors==pytest.approx([2**-.5,2**.5])


def test_support_is_checked_at_every_treatment_and_reference_in_both_repeats():
    counts=np.array([[[12,24,48],[0,12,24]],[[12,12,24],[20,40,80]]])
    supported,curves=contrast_curves(counts,np.ones((2,3)),[1,2],[0,0])
    assert supported.tolist()==[True,False]
    assert curves[:,0,:]==pytest.approx(np.array([[1.,2.],[0.,1.]]))
