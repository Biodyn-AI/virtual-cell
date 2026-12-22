"""Validate the native rSNAPsim boundary before handing arrays to C++."""

import numpy as np
import pytest

from vhcell.translation import prepare_inputs, simulate_trajectory, summarize_ensemble


def test_abi_inputs_are_contiguous_with_explicit_widths_and_a_spare_sentinel():
    values = prepare_inputs([2, 3, 4], [0, 1, 2], [0, 1, 1], 0.1, 10, 9, 7)
    assert values["rates"].dtype == np.float64
    assert values["probe"].dtype == np.int32
    assert values["times"].flags.c_contiguous
    assert values["ribosome_capacity"] >= 3


@pytest.mark.parametrize(
    ("rates", "times", "probe"),
    [([1, 0], [0, 1], [1, 1]), ([1, np.nan], [0, 1], [1, 1]),
     ([1, 1], [1, 0], [1, 1]), ([1, 1], [0, 0], [1, 1]),
     ([1, 1], [0, 1], [1]), ([1, 1], [0, 1], [1, 0]),
     ([1, 1], [0, 1], [0, 0.5])],
)
def test_invalid_arrays_are_rejected_before_native_execution(rates, times, probe):
    with pytest.raises(ValueError):
        prepare_inputs(rates, times, probe, 0.1, 10, 9, 1)


def test_zero_initiation_empty_state_is_absorbing_without_loading_a_library():
    result = simulate_trajectory("/does/not/exist.so", [1, 1], [0, 1, 2], [1, 1], initiation=0)
    assert np.array_equal(result, np.zeros(3, dtype=np.int32))


def test_monte_carlo_uncertainty_uses_independent_trajectory_means():
    # Temporal samples within one trace must not be treated as independent replicates.
    traces = np.array([[0, 2, 2], [0, 4, 4], [0, 6, 6]], dtype=np.int32)
    result = summarize_ensemble(traces, burnin_index=1)
    assert result["replicates"] == 3
    assert result["mean"] == pytest.approx(4)
    assert result["mean_standard_error"] == pytest.approx(2 / np.sqrt(3))


def test_buffer_budget_rejects_a_large_native_workspace():
    with pytest.raises(ValueError, match="workspace"):
        prepare_inputs(np.ones(10000), [0, 1], np.ones(10000), 0.1, 10, 1, 1)


def test_large_probe_weights_cannot_wrap_during_int32_conversion():
    with pytest.raises(ValueError, match="overflow"):
        prepare_inputs([1, 1], [0, 1], np.array([2**63, 2**63], dtype=np.uint64), 0.1, 10, 9, 1)


@pytest.mark.parametrize("footprint", [2**31, 2**32 + 1, np.uint64(2**63)])
def test_footprint_cannot_wrap_and_invalidate_native_packing_capacity(footprint):
    # A wrapped small footprint would permit more ribosomes than the Python
    # capacity allocation. Reject before attempting to load any foreign library.
    with pytest.raises(ValueError, match="32-bit"):
        simulate_trajectory("/does/not/exist.so", np.ones(40), [0, 1], np.ones(40), footprint=footprint)


@pytest.mark.parametrize("rate_name", ["initiation", "termination"])
@pytest.mark.parametrize("value_text", ["1e400", "1e-400"])
def test_scalar_rates_are_checked_in_actual_native_float64_precision(rate_name, value_text):
    # On the Linux host, long double has a wider range than the C double ABI.
    # Finite inputs must not become infinity or silently underflow to zero.
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("This platform's long double has no wider range than the ABI")
    value = np.longdouble(value_text)
    with pytest.raises(ValueError, match="64-bit"):
        simulate_trajectory("/does/not/exist.so", [1], [0, 1], [1], **{rate_name: value})


@pytest.mark.parametrize(("length", "footprint"), [(40, 1), (465, 9), (10, 9), (1, 9)])
def test_capacity_holds_native_gap_equal_to_footprint_and_an_empty_sentinel(length, footprint):
    # Native initiation at tail position R+1 inserts at1, leaving gap R.
    # A hop permitted at gap R+1 also leaves gap R: post-event spacing is >=R.
    packed_positions = list(range(length, 0, -footprint))
    values = prepare_inputs(np.ones(length), [0, 1], np.ones(length), 0.1, 10, footprint, 1)
    assert values["ribosome_capacity"] >= len(packed_positions) + 1
