"""Manufactured tests only: no retained model, parameter or trajectory input."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.projected_birth_forcing import (
    DenseStep,
    PiecewiseProjection,
    concentration_rate_per_minute,
    native_birth_rate,
)


def step(D=((2.0, 4.0), (1.0, 2.0)), **changes):
    options = dict(t_old=0.0, t=1.0, D=D, t_shift=(1.0,), denom=(1.0,),
                   coordinate_scales=(2.0, 4.0), coordinates=("m", "E"),
                   amount_basis="manufactured amount", concentration_unit="nM",
                   clock_unit="source_second", provenance="manufactured fixture")
    options.update(changes)
    return DenseStep(**options)


def quadratic(a, b, c):
    # In the retained basis 1,(u-1),(u-1)u/2, these D encode a+b*u+c*u**2.
    return step(D=((a + b + c, 1.0), (b + c, 0.0), (2 * c, 0.0)),
                t_shift=(1.0, 0.0), denom=(1.0, 2.0))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


@pytest.mark.parametrize("order", range(1, 6))
def test_scalar_kernel_preserves_scipy_operation_order(order):
    D = np.arange(2 * (order + 1), dtype=np.float64).reshape(order + 1, 2) / 31
    D[0] += 10
    shifts = np.arange(order, dtype=np.float64) * -0.25 + 1
    denominators = np.arange(1, order + 1, dtype=np.float64) * 0.5
    projected = step(D=D, t_shift=shifts, denom=denominators)
    for time in (0.0, 0.125, 0.5, 1.0):
        product = np.cumprod((time - shifts) / denominators)
        expected = np.dot(D[1:].T, product)
        expected += D[0]
        actual = projected.evaluate_amounts(time)
        assert actual.dtype == np.dtype("float64")
        assert actual.tobytes() == expected.tobytes()


def test_inputs_are_copied_and_signed_zero_is_retained():
    D = np.array([[2.0, 4.0], [-0.0, 0.0]])
    scales = np.array([2.0, 4.0])
    projected = step(D=D, coordinate_scales=scales)
    identity = projected.descriptor_sha256
    D[:] = -100
    scales[:] = 0
    assert projected.D[1][0].hex() == "-0x0.0p+0"
    assert projected.descriptor_sha256 == identity
    assert projected.evaluate_concentrations(0.5).tolist() == [1.0, 1.0]
    with pytest.raises((AttributeError, TypeError)):
        projected.t = 2


@pytest.mark.parametrize("bad", [True, np.bool_(False), 2**53 + 1, 10**400,
                                  complex(1, 0), float("nan"), float("inf"), "1"])
def test_non_binary64_inputs_are_rejected_without_silent_rounding(bad):
    with pytest.raises((TypeError, ValueError)):
        step(D=((bad, 4.0), (0.0, 0.0)))


def test_exactly_representable_large_integers_are_allowed():
    projected = step(D=((2**53 + 2, 2**54), (0, -0.0)))
    assert projected.D[0] == (float(2**53 + 2), float(2**54))
    assert projected.D[1][1].hex() == "-0x0.0p+0"


def test_concentrations_use_division_not_a_rounded_reciprocal():
    projected = step(D=((0.1, 1.0), (0.0, 0.0)), coordinate_scales=(7.0, 1.0))
    assert (0.1 / 7.0).hex() != (0.1 * (1.0 / 7.0)).hex()
    assert projected.evaluate_concentrations(0.5)[0].item().hex() == (0.1 / 7.0).hex()
    exact_amount = projected.power_coefficients()[0][0]
    assert exact_amount / Fraction.from_float(7.0) == Fraction.from_float(0.1) / 7


@pytest.mark.parametrize("changes", [
    {"D": ((1.0, 1.0),)}, {"D": ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))},
    {"D": ((1.0, 1.0),) * 7, "t_shift": (1.0,) * 6, "denom": (1.0,) * 6},
    {"t_shift": ()}, {"denom": (0.0,)}, {"denom": (-1.0,)},
    {"coordinate_scales": (0.0, 1.0)}, {"coordinate_scales": (1.0,)}, {"t": 0.0},
    {"coordinates": ("m", "m")}, {"amount_basis": ""}, {"provenance": ""},
])
def test_descriptor_domain_and_metadata_validation(changes):
    with pytest.raises((TypeError, ValueError)):
        step(**changes)


def test_scalar_domain_extrapolation_and_rounding_are_checked():
    projected = step()
    for bad in (-0.01, 1.01, [0.5], True, float("nan")):
        with pytest.raises((TypeError, ValueError)):
            projected.evaluate_amounts(bad)
    with pytest.raises(ValueError, match="negative"):
        step(D=((0.0, 1.0), (1.0, 0.0))).evaluate_amounts(0.5)
    with pytest.raises(ValueError, match="finite"):
        step(D=((1e308, 1.0), (-1e308, 0.0))).evaluate_amounts(0.0)
    with pytest.raises(ValueError, match="finite"):
        step(D=((1.0, 1.0), (0.0, 0.0)), coordinate_scales=(5e-324, 1.0)).evaluate_concentrations(0.5)


def test_exact_local_power_conversion_uses_supplied_basis_and_endpoints():
    projected = quadratic(1.0, -6.0, 9.0)
    assert projected.power_coefficients() == (
        (Fraction(1), Fraction(-6), Fraction(9)),
        (Fraction(1), Fraction(0), Fraction(0)),
    )
    shifted = step(t_old=2.0, t=4.0, t_shift=(4.0,), denom=(0.5,))
    assert shifted.power_coefficients()[0] == (Fraction(-2), Fraction(4))


def test_negative_bernstein_coefficient_alone_does_not_reject_positive_curve():
    # u**2-u+0.3125 is positive, although its initial middle Bernstein coefficient is negative.
    certificate = quadratic(0.3125, -1.0, 1.0).certify_nonnegative()
    assert certificate["status"] == "pass"
    first = certificate["coordinates"][0]
    assert Fraction(first["initial_bounds"]["lower"]) < 0
    assert first["nodes"] > 1
    assert first["negative_witness"] is None


@pytest.mark.parametrize("projected", [quadratic(1.0, -5.0, 5.0),
                                        quadratic(-0.25, 0.0, 1.0)])
def test_rejection_requires_an_exact_negative_witness(projected):
    certificate = projected.certify_nonnegative()
    assert certificate["status"] == "rejected"
    witness = certificate["coordinates"][0]["negative_witness"]
    u = Fraction(witness["u"])
    coefficients = projected.power_coefficients()[0]
    exact = sum(value * u**index for index, value in enumerate(coefficients))
    assert Fraction(witness["value"]) == exact < 0


def test_non_dyadic_touch_is_inconclusive_without_a_stronger_proof():
    certificate = quadratic(1.0, -6.0, 9.0).certify_nonnegative()
    assert certificate["status"] == "inconclusive"
    assert certificate["coordinates"][0]["negative_witness"] is None
    assert certificate["coordinates"][0]["depth"] == 12
    assert sum(item["nodes"] for item in certificate["coordinates"]) <= 4096


def test_zero_and_shared_node_budget_are_explicit():
    zero = step(D=((-0.0, 0.0), (0.0, -0.0))).certify_nonnegative()
    assert zero["status"] == "pass"
    limited = quadratic(0.3125, -1.0, 1.0).certify_nonnegative(max_nodes=1)
    assert limited["status"] == "inconclusive"
    assert sum(item["nodes"] for item in limited["coordinates"]) == 1
    assert sum(item["unresolved_subintervals"] for item in limited["coordinates"]) > 0
    for changes in ({"max_nodes": 0}, {"max_nodes": 4097}, {"max_nodes": True},
                    {"max_depth": -1}, {"max_depth": 13}, {"max_depth": False}):
        with pytest.raises((TypeError, ValueError)):
            step().certify_nonnegative(**changes)


def test_certificate_digests_bind_binary_basis_and_complete_report():
    projected = step()
    first = projected.certify_nonnegative()
    assert first == projected.certify_nonnegative()
    complete = dict(first)
    digest = complete.pop("certificate_sha256")
    assert hashlib.sha256(canonical(complete)).hexdigest() == digest
    assert first["descriptor_sha256"] == projected.descriptor_sha256
    negative_zero = step(D=((2.0, 4.0), (-0.0, 0.0)))
    positive_zero = step(D=((2.0, 4.0), (0.0, 0.0)))
    assert negative_zero.power_coefficients() == positive_zero.power_coefficients()
    assert negative_zero.descriptor_sha256 != positive_zero.descriptor_sha256


def test_piecewise_knot_ownership_is_explicit_without_hidden_averaging():
    first = step(D=((1.0, 1.0), (0.0, 0.0)))
    second = step(D=((2.0, 2.0), (0.0, 0.0)), t_old=1.0, t=2.0, t_shift=(2.0,))
    right = PiecewiseProjection((first, second), knot_owner="right")
    left = PiecewiseProjection((first, second), knot_owner="left")
    assert right.step_index(1.0) == 1
    assert left.step_index(1.0) == 0
    assert right.evaluate_amounts(1.0).tolist() == [2.0, 2.0]
    assert left.evaluate_amounts(1.0).tolist() == [1.0, 1.0]
    assert right.step_index(0.0) == 0 and right.step_index(2.0) == 1
    for bad in (-1.0, 3.0, float("inf")):
        with pytest.raises(ValueError):
            right.evaluate_concentrations(bad)


@pytest.mark.parametrize("changes", [{"t_old": 1.1}, {"t_old": 0.9},
                                      {"coordinate_scales": (1.0, 4.0)},
                                      {"clock_unit": "minute"},
                                      {"provenance": "different manufactured case"},
                                      {"coordinates": ("different", "E")}])
def test_piecewise_gaps_overlaps_and_context_mismatch_are_rejected(changes):
    second = step(t_old=1.0, t=2.0, t_shift=(2.0,), **changes) if "t_old" not in changes else step(t=2.0, t_shift=(2.0,), **changes)
    with pytest.raises(ValueError):
        PiecewiseProjection((step(), second), knot_owner="right")


def rate(m=0.1, E=0.1, **changes):
    options = dict(kappa=0.1, Km=0.2, source_volume=1.0,
                   concentration_unit="nM", clock_unit="source_second",
                   provenance="manufactured literal vTL grouping")
    options.update(changes)
    return native_birth_rate(m, E, **options)


def test_native_law_preserves_ratio_grouping_before_multiplication():
    expected = 0.1 * 0.1 * (0.1 / (0.2 + 0.1)) * 1.0 * 1e-9
    reassociated = 0.1 * 0.1 * 0.1 / (0.2 + 0.1) * 1.0 * 1e-9
    assert expected.hex() != reassociated.hex()
    assert rate().hex() == expected.hex()
    assert rate(kappa=0.0) == 0.0
    assert rate(E=0.0) == 0.0


@pytest.mark.parametrize("changes", [
    {"m": -1.0}, {"E": -1.0}, {"kappa": -1.0}, {"Km": 0.0},
    {"Km": -1.0}, {"source_volume": 0.0}, {"concentration_unit": "M"},
    {"clock_unit": "physical_second"}, {"provenance": ""}, {"kappa": True},
    {"m": 1e308, "kappa": 1e308}, {"E": 1e308, "Km": 1e308},
])
def test_native_law_domain_units_and_intermediate_finiteness(changes):
    with pytest.raises((TypeError, ValueError)):
        rate(**changes)


def test_minute_conversion_is_only_explicit_clock_and_target_volume_arithmetic():
    options = dict(target_volume=2.0, rate_clock_unit="source_second", provenance="manufactured")
    assert concentration_rate_per_minute(0.25, **options) == 7.5
    assert concentration_rate_per_minute(-0.0, **options).hex() == "-0x0.0p+0"
    for changes in ({"target_volume": 0}, {"rate_clock_unit": "physical_second"},
                    {"provenance": ""}):
        with pytest.raises((TypeError, ValueError)):
            concentration_rate_per_minute(0.25, **{**options, **changes})
