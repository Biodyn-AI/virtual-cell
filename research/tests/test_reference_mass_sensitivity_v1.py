"""Exact scaling and conservative presentation, using manufactured fractions."""
from fractions import Fraction as F
import importlib.util
import math
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1]/'scripts/derive_reference_mass_sensitivity_v1.py'
SPEC = importlib.util.spec_from_file_location('reference_mass_sensitivity', PATH)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_threshold_is_exact_and_boundary_admission_is_inclusive():
    rho = F(1, 3)
    threshold = analysis.threshold_mass_pg(rho)
    assert threshold == F(100, 3)
    assert analysis.scaled_rho(rho, threshold) == 1
    assert analysis.scaled_rho(rho, threshold-F(1, 1000)) > 1
    assert analysis.scaled_rho(rho, threshold+F(1, 1000)) < 1


def test_nondefault_reference_and_common_mass_cover_both_contexts():
    thresholds = [analysis.threshold_mass_pg(F(1, 8), F(40)),
                  analysis.threshold_mass_pg(F(3, 8), F(40))]
    assert thresholds == [5, 15]
    assert analysis.common_threshold(thresholds) == 15
    assert analysis.scaled_rho(F(3, 8), F(15), F(40)) == 1


def test_zero_demand_threshold_and_positive_mass_requirement():
    assert analysis.threshold_mass_pg(F(0)) == 0
    assert analysis.scaled_rho(F(0), F(1, 1000000)) == 0
    with pytest.raises(ValueError):
        analysis.scaled_rho(F(0), F(0))
    with pytest.raises(ValueError):
        analysis.common_threshold([])


@pytest.mark.parametrize('bad', [0, 1., True, '1/2', F(-1)])
def test_invalid_rho_rejected_without_implicit_units_or_float_conversion(bad):
    with pytest.raises(ValueError):
        analysis.threshold_mass_pg(bad)


@pytest.mark.parametrize('bad', [F(0), F(-1), 100, 100., True])
def test_invalid_reference_or_candidate_mass_rejected(bad):
    with pytest.raises(ValueError):
        analysis.threshold_mass_pg(F(1, 2), bad)
    with pytest.raises(ValueError):
        analysis.scaled_rho(F(1, 2), bad)


def test_binary64_display_is_the_least_representable_upper_bound():
    for exact in [F(0), F(1, 10), F(1, 3), F(1, 2**1075), F(15)]:
        upper = analysis.upward_binary64(exact)
        assert F.from_float(upper) >= exact
        if upper > 0:
            assert F.from_float(math.nextafter(upper, -math.inf)) < exact
    # The second case rounds to max-finite before the upward step overflows.
    for too_large in [F(2)**2000, F.from_float(float.fromhex('0x1.fffffffffffffp+1023'))+1]:
        with pytest.raises(ValueError):
            analysis.upward_binary64(too_large)
