from pathlib import Path
import math
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_foxo_class_i_targets import fit_exponent, normalized_occupancy


def test_baseline_saturation_and_known_donor_elasticity():
    baseline=9.03
    assert normalized_occupancy(baseline,baseline,60.)==1
    assert normalized_occupancy(1e10,baseline,60.)<8
    donor=[-.8,-1.7]
    target=[.3*math.log2(normalized_occupancy(baseline*2**x,baseline,60.)) for x in donor]
    assert fit_exponent(donor,target,baseline,60.)==pytest.approx(.3)
    assert fit_exponent(donor,[-x for x in target],baseline,60.)==0
    with pytest.raises(ValueError):fit_exponent([0.,0.],target,baseline,60.)
