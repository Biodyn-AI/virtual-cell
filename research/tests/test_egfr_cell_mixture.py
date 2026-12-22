import math
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_egfr_cell_mixture import mixture_fraction, mixed_log2


def test_weighted_median_fit_ignores_nondiscriminating_clock():
    assert mixture_fraction([1,1,1,.7],[0,.5,.5,.7],[.6,.8,.8,.1])==pytest.approx(.4)
    assert mixture_fraction([1,1],[0,0],[1.2,1.4])==0.


def test_equal_quantities_and_linear_rna_abundances():
    assert mixed_log2(0,-2,.5)==pytest.approx(math.log2(.625))
    assert mixed_log2(1,1,.75)==pytest.approx(1)
    with pytest.raises(ValueError):
        mixture_fraction([1,1],[1,1],[.6,.6])
