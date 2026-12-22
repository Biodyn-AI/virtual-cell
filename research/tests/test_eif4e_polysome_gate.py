from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_eif4e_polysome_gate import relative_gate


def test_fractional_free_factor_differs_from_fractional_births():
    assert relative_gate(10.,10.,0.5) == pytest.approx(2/3)
    assert relative_gate(10.,10.,2.) == pytest.approx(4/3)
    assert relative_gate(10.,10.,1.) == 1.
    for invalid in [0.,-1.,float('nan')]:
        with pytest.raises(ValueError):
            relative_gate(invalid,10.,1.)
