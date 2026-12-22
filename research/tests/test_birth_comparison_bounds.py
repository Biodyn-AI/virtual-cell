"""Manufactured scalar proofs only; no source, model, trajectory or LP reads."""

from dataclasses import FrozenInstanceError
from decimal import Decimal
from fractions import Fraction as F
import math
import sys

import pytest

from vhcell.birth_comparison_bounds import comparison_bounds, outward_float64_upper


def parameters(**changes):
    values = dict(active0=F(1, 10), inactive0=F(3, 10), rna0=F(1, 50),
        kon=2, koff=1, alpha=F(3, 2), beta=F(1, 2), decay=2,
        kappa=5, volume=F(7, 11), eif4e_Km=3)
    values.update(changes)
    return values


def test_exact_asymmetric_fixture_uses_equilibrium_and_forced_RNA_maxima():
    bounds = comparison_bounds(**parameters())
    # P=2/5; equilibrium occupancy2P/3 dominates a0. The induced
    # transcription density is twice that occupancy; d=2 cancels it.
    assert (bounds.A, bounds.B, bounds.M) == (F(4, 15), F(8, 15), F(4, 15))
    assert bounds.TC == F(56, 165 * 10**9)
    assert bounds.TL == F(28, 33 * 10**9)
    assert all(type(value) is F for value in (bounds.A, bounds.B, bounds.M, bounds.TC, bounds.TL))
    with pytest.raises(FrozenInstanceError):
        bounds.A = F(0)


def test_initial_active_and_RNA_values_can_dominate_both_equilibria():
    bounds = comparison_bounds(**parameters(active0=F(3, 5), inactive0=F(1, 5),
        kon=1, koff=3, alpha=F(1, 4), beta=0, decay=F(1, 2), rna0=F(7, 10),
        kappa=2, volume=1))
    assert (bounds.A, bounds.B, bounds.M) == (F(3, 5), F(3, 20), F(7, 10))
    assert (bounds.TC, bounds.TL) == (F(3, 20 * 10**9), F(7, 5 * 10**9))


def test_zero_promoter_and_RNA_anchors_give_exact_zero_birth_bounds():
    bounds = comparison_bounds(**parameters(active0=0, inactive0=0, rna0=0))
    assert (bounds.A, bounds.B, bounds.M, bounds.TC, bounds.TL) == (F(0),) * 5


def test_transcription_off_keeps_existing_RNA_and_possible_translation():
    bounds = comparison_bounds(**parameters(alpha=0, beta=0, rna0=F(7, 10)))
    assert bounds.A == F(4, 15)
    assert bounds.B == bounds.TC == 0
    assert bounds.M == F(7, 10) and bounds.TL == F(49, 22 * 10**9)


def test_zero_translation_coefficient_does_not_erase_RNA_bound():
    bounds = comparison_bounds(**parameters(kappa=0))
    assert bounds.TL == 0 and bounds.TC == F(56, 165 * 10**9)


@pytest.mark.parametrize("kon,koff,expected", [(0, 3, F(1, 10)), (3, 0, F(2, 5))])
def test_one_zero_switch_rate_is_valid(kon, koff, expected):
    assert comparison_bounds(**parameters(kon=kon, koff=koff)).A == expected


def test_actual_binary_float_anchors_are_not_replaced_by_decimal_literals():
    binary = comparison_bounds(**parameters(active0=0.1, inactive0=1., kon=1, koff=10))
    decimal = comparison_bounds(**parameters(active0=F(1, 10), inactive0=1, kon=1, koff=10))
    assert binary.A == F.from_float(0.1) > decimal.A == F(1, 10)
    assert binary.B > decimal.B


def test_all_float_inputs_mean_their_actual_binary_values():
    supplied = parameters(active0=0.1, inactive0=0.3, rna0=0.2, kon=0.7, koff=0.4,
        alpha=0.6, beta=0.8, decay=0.9, kappa=0.5, volume=0.11, eif4e_Km=0.13)
    exact = {name: F.from_float(value) for name, value in supplied.items()}
    assert comparison_bounds(**supplied) == comparison_bounds(**exact)


def test_positive_Km_is_a_domain_guard_not_an_unmeasured_EIF4E_value():
    assert comparison_bounds(**parameters(eif4e_Km=F(1, 10**300))) == comparison_bounds(
        **parameters(eif4e_Km=F(10**300)))


def test_proved_zero_induction_factor_does_not_change_a_raw_beta_parameter():
    manufactured_source = {"beta": F(1, 10), "induction_factor": F(0)}
    effective = manufactured_source["beta"] * manufactured_source["induction_factor"]
    sharp = comparison_bounds(**parameters(beta=effective))
    loose = comparison_bounds(**parameters(beta=manufactured_source["beta"]))
    assert sharp.B == sharp.A * F(3, 2) < loose.B
    assert manufactured_source == {"beta": F(1, 10), "induction_factor": F(0)}


def test_reference_volume_changes_only_the_two_amount_rate_bounds():
    original = comparison_bounds(**parameters())
    larger = comparison_bounds(**parameters(volume=F(21, 11)))
    assert (original.A, original.B, original.M) == (larger.A, larger.B, larger.M)
    assert (larger.TC, larger.TL) == (3 * original.TC, 3 * original.TL)


@pytest.mark.parametrize("field", list(parameters()))
def test_every_input_rejects_a_negative_value(field):
    with pytest.raises(ValueError):
        comparison_bounds(**parameters(**{field: F(-1, 10**50)}))


@pytest.mark.parametrize("field", ["decay", "volume", "eif4e_Km"])
def test_required_positive_denominators_reject_zero(field):
    with pytest.raises(ValueError):
        comparison_bounds(**parameters(**{field: 0}))


def test_no_total_switch_rate_is_outside_the_selected_scope():
    with pytest.raises(ValueError):
        comparison_bounds(**parameters(kon=0, koff=0))


@pytest.mark.parametrize("value", [True, False, 1 + 0j, 0j, None, "0.1", Decimal("0.1"), []])
def test_noncanonical_scalar_types_are_rejected_before_conversion(value):
    with pytest.raises(TypeError):
        comparison_bounds(**parameters(active0=value))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_floats_are_rejected(value):
    with pytest.raises(ValueError):
        comparison_bounds(**parameters(active0=value))


def test_exact_arithmetic_does_not_overflow_before_explicit_float_export():
    bounds = comparison_bounds(**parameters(alpha=F(10**500), beta=0))
    assert isinstance(bounds.TC, F) and bounds.TC > F.from_float(sys.float_info.max)
    with pytest.raises(OverflowError):
        outward_float64_upper(bounds.TC)


@pytest.mark.parametrize("exact,expected", [
    (F(0), 0.), (F(3, 2), 1.5),
    (F(1) + F(1, 2**54), math.nextafter(1., math.inf)),
    (F(1) + F(3, 2**54), math.nextafter(1., math.inf)),
    (F.from_float(sys.float_info.max), sys.float_info.max),
    (F(1, 2**1075), math.nextafter(0., math.inf)),
    (F(1, 2**2000), math.nextafter(0., math.inf)),
])
def test_export_is_the_smallest_finite_binary64_upper_bound(exact, expected):
    upper = outward_float64_upper(exact)
    assert upper == expected and math.isfinite(upper) and F.from_float(upper) >= exact
    if exact > 0:
        assert F.from_float(math.nextafter(upper, -math.inf)) < exact


@pytest.mark.parametrize("exact", [F.from_float(sys.float_info.max) + 1, F(10**500)])
def test_no_finite_float_upper_bound_raises_instead_of_claiming_infinity(exact):
    with pytest.raises(OverflowError):
        outward_float64_upper(exact)


@pytest.mark.parametrize("value,error", [(-1, ValueError), (math.nan, ValueError),
    (math.inf, ValueError), (1 + 0j, TypeError), (True, TypeError)])
def test_float_export_also_enforces_its_nonnegative_exact_scalar_domain(value, error):
    with pytest.raises(error):
        outward_float64_upper(value)


def test_signed_zero_is_mathematical_zero_without_mutating_the_anchor():
    anchor = -0.
    bounds = comparison_bounds(**parameters(active0=anchor, inactive0=0, rna0=0))
    assert bounds.A == 0 and outward_float64_upper(anchor) == 0
    assert math.copysign(1., anchor) == -1.


def test_manufactured_Hill_and_translation_values_obey_the_comparison_bounds():
    bounds = comparison_bounds(**parameters())
    for first, second in [(F(0), F(0)), (F(-3), F(2)), (F(10**20), F(1, 10**20))]:
        z = first**4 + second**4
        hill = z / (1 + z)
        forcing = bounds.A * (F(3, 2) + F(1, 2) * hill)
        assert 0 <= forcing <= bounds.B
        for eif4e in (F(0), F(1, 10**30), F(10**30)):
            request = F(7, 11 * 10**9) * 5 * bounds.M * eif4e / (3 + eif4e)
            assert 0 <= request <= bounds.TL
