from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_multistudy_rna_pulse import integrated_stock


def test_integrated_pulse_handles_both_sides_of_switch_and_unchanged_gene():
    values=integrated_stock([60.,120.],[1.,0.],60.,[0,30,60,120,180])
    assert values[0] == pytest.approx([1.,2.-2**-.5,1.5,1.25,1.125],abs=1e-10)
    assert np.array_equal(values[1],np.ones(5))
