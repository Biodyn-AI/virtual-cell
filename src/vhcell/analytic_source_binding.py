"""Linear amount bridge for analytic native promoters and existing birth tails.

No source, model, solver or file is constructed here. The caller must bind the
actual observer, source, controls, registry and coordinate map. In particular,
passed registry metadata cannot authenticate an arbitrary full observer.
"""

import math

import numpy as np
from scipy.sparse import csr_matrix


def _array(values, width, *, vector=False):
    if np.iscomplexobj(values):
        raise ValueError("Real coordinates required")
    result = np.asarray(values, dtype=np.float64)
    if (result.ndim not in ((1,) if vector else (1, 2))
            or result.shape[-1] != width or not np.all(np.isfinite(result))):
        raise ValueError("Finite coordinates in the exact declared order required")
    return result


def _bits_equal(left, right):
    return np.array_equal(left.view(np.uint64), right.view(np.uint64))


def _mapping(full_coordinates):
    species = tuple(full_coordinates.species)
    if not species or len(set(species)) != len(species):
        raise ValueError("Unique full coordinate identifiers required")
    scales = _array(full_coordinates.scales, len(species), vector=True).copy()
    if np.any(scales <= 0):
        raise ValueError("Positive unchanged diagonal coordinate scales required")
    return species, scales


def _entry_arrays(entry):
    species = tuple(entry["species"])
    scales = _array(entry["scales"], len(species), vector=True)
    raw = _array(entry["constructor_C0"], len(species), vector=True)
    q0 = _array(entry["solver_Q0"], len(species), vector=True)
    entered = _array(entry["entry_C0"], len(species), vector=True)
    if (len(set(species)) != len(species) or np.any(scales <= 0)
            or not _bits_equal(q0, raw * scales)
            or not _bits_equal(entered, q0 / scales)):
        raise ValueError("Entry record must retain the exact linear encode/decode path")
    return species, scales, raw, q0, entered


def capture_entry(full_coordinates, raw_initial):
    """Record C0, exact original Q0=D*C0, and first-callback Centry=Q0/D.

    The full map is called exactly once in each direction. Verify its diagonal
    behavior rather than silently accepting an unrelated nonlinear transform.
    The observer's constructor metadata is neither overwritten nor relabeled.
    """
    species, scales = _mapping(full_coordinates)
    raw = _array(raw_initial, len(species), vector=True).copy()
    q0 = _array(full_coordinates.encode(raw.copy()), len(species), vector=True).copy()
    entered = _array(full_coordinates.decode(q0.copy()), len(species), vector=True).copy()
    entry = {"species": species, "scales": scales, "constructor_C0": raw,
             "solver_Q0": q0, "entry_C0": entered}
    _entry_arrays(entry)
    return entry


class ProjectedCoordinates:
    """Select the existing full diagonal D; do not create a new unit convention."""

    def __init__(self, full_coordinates, kept_indices):
        species, scales = _mapping(full_coordinates)
        keep = tuple(kept_indices)
        if (not keep or any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
                            or not 0 <= i < len(species) for i in keep)
                or len(set(keep)) != len(keep)):
            raise ValueError("Unique in-range integer projection indices required")
        self.kept_indices = tuple(int(i) for i in keep)
        self.species = tuple(species[i] for i in keep)
        self.scales = scales[list(keep)].copy()

    def encode(self, values):
        return _array(values, len(self.species)) * self.scales

    def decode(self, values):
        return _array(values, len(self.species)) / self.scales

    def scaled_atol(self, native_atol):
        if np.iscomplexobj(native_atol):
            raise ValueError("Positive real native absolute tolerances required")
        values = np.broadcast_to(np.asarray(native_atol, dtype=np.float64), self.scales.shape)
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("Positive finite native absolute tolerances required")
        return values * self.scales

    def push_jacobian(self, native_jacobian):
        matrix = csr_matrix(native_jacobian)
        if (np.iscomplexobj(matrix.data) or matrix.shape != (len(self.species), len(self.species))
                or not np.all(np.isfinite(matrix.data))):
            raise ValueError("Finite real reduced native Jacobian required")
        return matrix.multiply(self.scales[:, None]).multiply((1 / self.scales)[None, :]).tocsc()


class ReducedBirthRHS:
    """Reconstruct native promoters, append existing counters, delegate once.

    Its initial_state explicitly denotes Centry[K], unlike the unchanged full
    observer's raw constructor C0. The schedule remains native-only. All counter
    coordinates are retained in original order and receive the full observer's
    unchanged derivatives. Actual source/owner independence is caller-bound.
    """

    def __init__(self, full_observer, schedule, entry, event_names, *, segment_start=0.):
        species, scales, raw, q0, entered = _entry_arrays(entry)
        names = tuple(event_names)
        native_count = len(schedule.species)
        tail = tuple("cumulative_" + name + "_birth_reference" for name in names)
        if (not names or len(set(names)) != len(names)
                or tuple(full_observer.species) != species
                or tuple(full_observer.base.species) != schedule.species
                or tuple(event.name for event in full_observer.events) != names
                or species != (*schedule.species, *tail)):
            raise ValueError("Exact native-prefix and original event-tail identities required")
        actual = _array(full_observer.initial_state, len(species), vector=True)
        actual_native = _array(full_observer.base.initial_state, native_count, vector=True)
        if (not _bits_equal(actual, raw) or not _bits_equal(actual_native, raw[:native_count])
                or np.any(raw[native_count:] != 0)):
            raise ValueError("Unchanged raw constructor metadata and zero birth counters required")
        if np.iscomplexobj(segment_start):
            raise ValueError("Real source segment start required")
        self.segment_start = float(segment_start)
        if not math.isfinite(self.segment_start):
            raise ValueError("Finite source segment start required")
        if not _bits_equal(entered[list(schedule.promoter_indices)], schedule.values(self.segment_start)):
            raise ValueError("Schedule must anchor to the actual first-callback promoter bits")
        self.schedule, self.full_observer = schedule, full_observer
        self.kept_indices = (*schedule.retained_indices, *range(native_count, len(species)))
        self.native_retained_count = len(schedule.retained_indices)
        self.species = tuple(species[i] for i in self.kept_indices)
        self.initial_state = entered[list(self.kept_indices)].copy()
        self.original_solver_Q0 = q0[list(self.kept_indices)].copy()
        self.original_projected_scales = scales[list(self.kept_indices)].copy()
        pattern = csr_matrix(full_observer.sparsity, dtype=bool)
        if pattern.shape != (len(species), len(species)):
            raise ValueError("Full native/counter sparsity shape required")
        keep = list(self.kept_indices)
        self.sparsity = pattern[keep, :][:, keep].copy()
        self.calls = 0

    def _source_time(self, local_time):
        if np.iscomplexobj(local_time):
            raise ValueError("Real local segment time required")
        local_time = float(local_time)
        source_time = self.segment_start + local_time
        if not math.isfinite(local_time) or local_time < 0 or not math.isfinite(source_time):
            raise ValueError("Finite nonnegative local segment time required")
        return source_time

    def reconstruct(self, local_time, retained):
        values = _array(retained, len(self.species), vector=True)
        native = self.schedule.reconstruct(self._source_time(local_time), values[:self.native_retained_count])
        return np.concatenate((native, values[self.native_retained_count:]))

    def __call__(self, local_time, retained):
        full = self.reconstruct(local_time, retained)
        self.calls += 1
        derivative = self.full_observer(self._source_time(local_time), full)
        return _array(derivative, len(full), vector=True)[list(self.kept_indices)].copy()


class ProjectedAmountRHS:
    """Evaluate D[K]*f_reduced(t,q/D[K]) with the ORIGINAL projected solver Q0."""

    def __init__(self, native, coordinates, initial_coordinates):
        if tuple(native.species) != tuple(coordinates.species):
            raise ValueError("Projected coordinate/native species orders differ")
        q0 = _array(initial_coordinates, len(native.species), vector=True).copy()
        if (tuple(coordinates.kept_indices) != tuple(native.kept_indices)
                or not _bits_equal(coordinates.scales, native.original_projected_scales)
                or not _bits_equal(q0, native.original_solver_Q0)
                or not _bits_equal(coordinates.decode(q0), native.initial_state)):
            raise ValueError("Exact original projected scales, indices, Q0 and entry state required")
        self.native, self.coordinates = native, coordinates
        self.species, self.sparsity = tuple(native.species), native.sparsity
        self.initial_state = q0

    def __call__(self, local_time, coordinates):
        return self.coordinates.encode(self.native(local_time, self.coordinates.decode(coordinates)))
