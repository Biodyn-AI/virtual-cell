"""Synthetic linear-coordinate bridge checks; no source/model/ODE evaluation."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vhcell.analytic_promoters import PromoterSchedule
from vhcell.analytic_source_binding import (
    ProjectedAmountRHS, ProjectedCoordinates, ReducedBirthRHS, capture_entry,
)


SOURCE = "a" * 64
NAMES = ("ag_X", "P", "ig_X", "cumulative_A_birth_reference", "cumulative_B_birth_reference")


class FullCoordinates:
    species = NAMES
    scales = np.array([3., 7e-9, 1. / 3., 5e-12, 5e-12])

    def encode(self, values): return np.asarray(values) * self.scales
    def decode(self, values): return np.asarray(values) / self.scales


class FullObserver:
    """Synthetic two-event callback with ignored counter inputs."""
    species = NAMES
    events = (SimpleNamespace(name="A"), SimpleNamespace(name="B"))
    sparsity = csr_matrix([[1, 0, 1, 0, 0], [1, 1, 0, 0, 0],
                          [1, 0, 1, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0]], dtype=bool)

    def __init__(self):
        self.initial_state = np.array([.1, 7., .7, 0., 0.])
        self.base = SimpleNamespace(species=NAMES[:3], initial_state=self.initial_state[:3].copy())
        self.seen = []

    def __call__(self, time, full):
        self.seen.append((time, full.copy()))
        active, protein, inactive = full[:3]
        net = (2. * inactive - 3. * active) / 4.
        return np.array([net, active + 2. * protein + time, -net,
                         active + protein, inactive + protein**2])


def system(reference_time=0.):
    coordinates, observer = FullCoordinates(), FullObserver()
    entry = capture_entry(coordinates, observer.initial_state)
    registry = {"schema": "source_invariant_registry_v1", "passed": True,
        "source_sha256": SOURCE,
        "counts": {"source_species": 3, "stationary_promoter_pairs": 1,
                   "constant_promoter_coordinates": 2},
        "promoter_columns": ["index", "gene", "compartment", "initial_pattern",
                             "kon_parameter", "koff_parameter", "clock"],
        "promoter_rows": [[1, "X", "C", 0, "on", "off", 0]],
        "initial_patterns": [["unused literal reference"]],
        "fast_clock_columns": ["compartment", "kon_fraction", "koff_fraction",
                               "decay_magnitude_per_source_second"],
        "fast_clocks": [["C", "2", "3", "5/4"]]}
    schedule = PromoterSchedule(registry, NAMES[:3], entry["entry_C0"][:3],
        {"on": 2., "off": 3.}, {"C": 4.}, expected_source_sha256=SOURCE,
        reference_time=reference_time)
    reduced = ReducedBirthRHS(observer, schedule, entry, ("A", "B"), segment_start=reference_time)
    projected = ProjectedCoordinates(coordinates, reduced.kept_indices)
    amounts = ProjectedAmountRHS(reduced, projected, entry["solver_Q0"][list(reduced.kept_indices)])
    return observer, coordinates, entry, schedule, reduced, projected, amounts


def test_entry_capture_preserves_raw_metadata_and_the_real_decode_roundtrip():
    observer, coordinates, entry, schedule, reduced, projected, amounts = system()
    raw = np.array([.1, 7., .7, 0., 0.])
    np.testing.assert_array_equal(observer.initial_state.view(np.uint64), raw.view(np.uint64))
    np.testing.assert_array_equal(observer.base.initial_state, raw[:3])
    np.testing.assert_array_equal(entry["constructor_C0"], raw)
    np.testing.assert_array_equal(entry["solver_Q0"], coordinates.encode(raw))
    np.testing.assert_array_equal(entry["entry_C0"], coordinates.decode(coordinates.encode(raw)))
    assert entry["entry_C0"][0] != raw[0]  # A manufactured, actual binary64 roundtrip difference.
    np.testing.assert_array_equal(schedule.values(0.), entry["entry_C0"][[0, 2]])
    np.testing.assert_array_equal(reduced.initial_state, entry["entry_C0"][[1, 3, 4]])
    np.testing.assert_array_equal(amounts.initial_state.view(np.uint64), entry["solver_Q0"][[1, 3, 4]].view(np.uint64))
    assert observer.seen == []


def test_projection_map_retains_selected_diagonal_without_full_vector_misuse():
    _, full, _, _, reduced, mapping, _ = system()
    assert reduced.kept_indices == (1, 3, 4)
    assert mapping.species == tuple(NAMES[i] for i in (1, 3, 4))
    q = np.array([[1e-8, -2e-20, 3e-20], [2e-8, 0., 0.]])
    np.testing.assert_array_equal(mapping.decode(q), q / full.scales[[1, 3, 4]])
    np.testing.assert_array_equal(mapping.encode(mapping.decode(q)), mapping.decode(q) * full.scales[[1, 3, 4]])
    full_atol = np.array([1e-18, 1e-12, 1e-12, 1e-12, 1e-12])
    np.testing.assert_array_equal(mapping.scaled_atol(full_atol[[1, 3, 4]]),
                                  (full_atol * full.scales)[[1, 3, 4]])
    jacobian = csr_matrix([[2., 0., 0.], [1., 0., 0.], [14., 0., 0.]])
    expected = mapping.scales[:, None] * jacobian.toarray() / mapping.scales[None, :]
    np.testing.assert_array_equal(mapping.push_jacobian(jacobian).toarray(), expected)


def test_callback_composes_native_schedule_and_unmodified_counter_tail_once():
    observer, _, _, schedule, reduced, projected, amounts = system(reference_time=5.)
    retained = np.array([-2e-12, .25, -.5])
    full = reduced.reconstruct(2., retained)
    np.testing.assert_array_equal(full[[0, 2]], schedule.values(7.))
    np.testing.assert_array_equal(full[[1, 3, 4]], retained)
    expected = observer(7., full)[[1, 3, 4]]
    observer.seen.clear()
    np.testing.assert_array_equal(reduced(2., retained), expected)
    assert reduced.calls == len(observer.seen) == 1
    assert observer.seen[0][0] == 7.
    np.testing.assert_array_equal(observer.seen[0][1], full)
    np.testing.assert_array_equal(retained, [-2e-12, .25, -.5])
    q = projected.encode(retained)
    actual = amounts(2., q)
    decoded = projected.decode(q)
    expected = projected.encode(observer(7., reduced.reconstruct(2., decoded))[[1, 3, 4]])
    np.testing.assert_array_equal(actual, expected)


def test_projected_jacobian_uses_native_perturbations_then_diagonal_similarity():
    _, _, _, _, reduced, projected, amounts = system()
    state = np.array([7., 0., 0.])
    native_jacobian = np.column_stack([(reduced(.2, state + np.eye(3)[i] * .01)
                                       - reduced(.2, state - np.eye(3)[i] * .01)) / .02
                                      for i in range(3)])
    np.testing.assert_allclose(native_jacobian, [[2., 0., 0.], [1., 0., 0.], [14., 0., 0.]], rtol=1e-12, atol=0)
    q = projected.encode(state)
    amount_jacobian = np.column_stack([(amounts(.2, q + projected.encode(np.eye(3)[i] * .01))
                                       - amounts(.2, q - projected.encode(np.eye(3)[i] * .01)))
                                      / (projected.scales[i] * .02) for i in range(3)])
    np.testing.assert_allclose(amount_jacobian, projected.push_jacobian(native_jacobian).toarray(), rtol=2e-12, atol=0)
    np.testing.assert_array_equal(reduced.sparsity.toarray(), [[True, False, False], [True, False, False], [True, False, False]])


@pytest.mark.parametrize("field", ["raw", "entry", "q0", "base", "events", "order"])
def test_entry_level_binding_mismatch_rejects_without_calling_observer(field):
    observer, _, entry, schedule, _, _, _ = system()
    entry = deepcopy(entry)
    if field == "raw": entry["constructor_C0"][0] = np.nextafter(entry["constructor_C0"][0], np.inf)
    if field == "entry": entry["entry_C0"][0] = np.nextafter(entry["entry_C0"][0], np.inf)
    if field == "q0": entry["solver_Q0"][1] = np.nextafter(entry["solver_Q0"][1], np.inf)
    if field == "base": observer.base.initial_state[0] = 2.
    if field == "events": observer.events = tuple(reversed(observer.events))
    if field == "order": observer.species = tuple(reversed(observer.species))
    with pytest.raises(ValueError): ReducedBirthRHS(observer, schedule, entry, ("A", "B"))
    assert observer.seen == []


def test_amount_initializer_is_copied_exactly_and_mismatch_fails():
    _, _, _, _, reduced, coordinates, amounts = system()
    q0 = amounts.initial_state.copy()
    bound = ProjectedAmountRHS(reduced, coordinates, q0)
    q0[:] = 3.
    assert not np.array_equal(bound.initial_state, q0)
    wrong = bound.initial_state.copy()
    wrong[0] = np.nextafter(wrong[0], np.inf)
    with pytest.raises(ValueError): ProjectedAmountRHS(reduced, coordinates, wrong)


def test_amount_initializer_requires_original_bits_even_when_decode_aliases():
    native = SimpleNamespace(species=("X",), initial_state=np.array([.3]),
        sparsity=csr_matrix([[True]]), original_solver_Q0=np.array([.3 * 3.]),
        original_projected_scales=np.array([3.]), kept_indices=(0,))
    coordinates = ProjectedCoordinates(SimpleNamespace(species=("X",), scales=[3.]), (0,))
    alias = np.nextafter(native.original_solver_Q0, np.inf)
    np.testing.assert_array_equal(coordinates.decode(alias), native.initial_state)
    assert not np.array_equal(alias.view(np.uint64), native.original_solver_Q0.view(np.uint64))
    with pytest.raises(ValueError): ProjectedAmountRHS(native, coordinates, alias)


def test_zero_counter_initials_cannot_hide_a_changed_counter_unit_scale():
    _, full, _, _, reduced, _, amounts = system()
    wrong_full = FullCoordinates()
    wrong_full.scales = full.scales.copy()
    wrong_full.scales[3] *= 3.
    wrong = ProjectedCoordinates(wrong_full, reduced.kept_indices)
    np.testing.assert_array_equal(wrong.decode(amounts.initial_state), reduced.initial_state)
    with pytest.raises(ValueError): ProjectedAmountRHS(reduced, wrong, amounts.initial_state)


def test_nonzero_tiny_scale_decode_alias_does_not_authenticate_the_diagonal():
    scale, q0 = np.float64(1e-200), np.array([9e-200])
    native = SimpleNamespace(species=("X",), initial_state=np.array([9.]),
        sparsity=csr_matrix([[True]]), original_solver_Q0=q0,
        original_projected_scales=np.array([scale]), kept_indices=(0,))
    changed = np.nextafter(scale, np.inf)
    coordinates = ProjectedCoordinates(SimpleNamespace(species=("X",), scales=[changed]), (0,))
    np.testing.assert_array_equal(coordinates.decode(q0), native.initial_state)
    assert changed != scale
    with pytest.raises(ValueError): ProjectedAmountRHS(native, coordinates, q0)


@pytest.mark.parametrize("where", ["raw", "time", "retained", "full_result", "amount"])
@pytest.mark.parametrize("bad", [complex(1., 1.), float("nan"), float("inf")])
def test_nonreal_or_nonfinite_values_fail_without_silent_coercion(where, bad):
    observer, coordinates, _, _, reduced, projected, amounts = system()
    with pytest.raises(ValueError):
        if where == "raw": capture_entry(coordinates, [bad, 7., .7, 0., 0.])
        elif where == "time": reduced(bad, [7., 0., 0.])
        elif where == "retained": reduced(0., [bad, 0., 0.])
        elif where == "amount": amounts(0., [bad, 0., 0.])
        else:
            reduced.full_observer = lambda t, y: np.array([bad, 1., 2., 3., 4.])
            reduced(0., [7., 0., 0.])


@pytest.mark.parametrize("indices", [(1, 1), (-1,), (5,), (1.5,)])
def test_invalid_projection_indices_reject(indices):
    with pytest.raises(ValueError): ProjectedCoordinates(FullCoordinates(), indices)


def test_non_diagonal_mapping_or_bad_jacobian_cannot_masquerade_as_parent_map():
    full = FullCoordinates()
    full.encode = lambda x: np.log(np.asarray(x) + 1.)
    with pytest.raises(ValueError): capture_entry(full, [.1, 7., .7, 0., 0.])
    _, _, _, _, _, projected, _ = system()
    with pytest.raises(ValueError): projected.push_jacobian(np.eye(2))
    with pytest.raises(ValueError): projected.scaled_atol([1e-12, -1e-12, 1e-12])
