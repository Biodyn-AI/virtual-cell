from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from score_macdougall_phase_mixture import two_clock_limits, minimum_error


def test_phase_independent_and_phase_dependent_loading_have_distinct_attainable_bounds():
    base = [0.8,0.1,0.1]
    final = [0.4,0.4,0.2]
    assert two_clock_limits(base, final, False) == pytest.approx((0.5,4.))
    assert two_clock_limits(base, final, True) == pytest.approx((0.125,8.))


def test_identical_compositions_force_constant_after_reference_normalization():
    fractions=np.array([[.6,.3,.1]]*3)
    for variable in (False,True):
        err=minimum_error(fractions,[1,2,.5],variable)
        assert err == pytest.approx(1.,abs=1e-5)


def test_measured_mixtures_of_fixed_numerators_and_denominators_are_feasible():
    f=np.array([[.7,.2,.1],[.5,.25,.25],[.1,.3,.6],[.3,.5,.2]])
    y=f@np.array([.2,.8,4.])/(f@np.array([2.,1.,.2]))
    assert minimum_error(f, y/y[0], True)<1e-5


def test_the_same_measurement_remains_a_unit_reference_in_the_digitization_sensitivity():
    import gzip
    import json
    f=Path(__file__).resolve().parents[1]/"results/macdougall_phase_mixture.json.gz"
    ref=json.loads(gzip.decompress(f.read_bytes()))["ranges_vs_starved"]["starved"]
    assert all(s["nominal"]==s["outer_one_pixel"]==[1.,1.] for s in ref.values())
