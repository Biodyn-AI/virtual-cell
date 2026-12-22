"""Analytic isolated promoters, anchored to actual binary64 initial values.

The caller must authenticate the registry, bind the supplied parameters/volumes
and full RHS to its source, and prove that the pairs are isolated. A passed JSON
registry does not authenticate a callable. This module neither reads source XML
nor constructs a model. It preserves the source's numerical clock and gross
extents; it does not establish physical gene counts or bitwise engine identity.
"""

import math
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix


PAIR_COLUMNS = ["index", "gene", "compartment", "initial_pattern",
                "kon_parameter", "koff_parameter", "clock"]
CLOCK_COLUMNS = ["compartment", "kon_fraction", "koff_fraction",
                 "decay_magnitude_per_source_second"]


def _finite(value):
    if np.iscomplexobj(value):
        raise ValueError("Real numeric values required")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Finite numeric values required")
    return value


def _vector(values, size):
    if np.iscomplexobj(values):
        raise ValueError("Real state vectors required")
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (size,) or not np.all(np.isfinite(values)):
        raise ValueError("One finite vector in the declared full or retained order required")
    return values


class PromoterSchedule:
    """General solution of a'=(kon*i-koff*a)/V, i'=-a' in source time.

    Actual coefficients must equal the binary64 parsing of registry literals;
    actual initials may differ from published stationary initials. Exact binary
    rational residuals describe an ideal real ODE with those binary-valued
    inputs, not the native engine's rounded multiplication/subtraction sequence.
    Values follow native promoter order; gross-flow rows follow registry order,
    with columns (activation extent, inactivation extent), WITHOUT division by V.
    """

    def __init__(self, registry, species, initial, parameters, volumes, *,
                 expected_source_sha256, reference_time=0.0):
        if (not isinstance(expected_source_sha256, str)
                or len(expected_source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in expected_source_sha256)
                or registry.get("schema") != "source_invariant_registry_v1"
                or registry.get("passed") is not True
                or registry.get("source_sha256") != expected_source_sha256
                or registry.get("promoter_columns") != PAIR_COLUMNS
                or registry.get("fast_clock_columns") != CLOCK_COLUMNS):
            raise ValueError("Matching source-bound registry schema and digest required")
        self.source_sha256 = expected_source_sha256
        self.reference_time = _finite(reference_time)
        self.species = tuple(species)
        if (not self.species or any(not isinstance(s, str) or not s for s in self.species)
                or len(set(self.species)) != len(self.species)):
            raise ValueError("Unique ordered species identifiers required")
        self._initial = _vector(initial, len(self.species)).copy()
        rows, clocks = registry["promoter_rows"], registry["fast_clocks"]
        counts = registry["counts"]
        if (not rows or counts["source_species"] != len(self.species)
                or counts["stationary_promoter_pairs"] != len(rows)
                or counts["constant_promoter_coordinates"] != 2 * len(rows)):
            raise ValueError("Registry coordinate counts differ from the supplied state")
        positions = {name: index for index, name in enumerate(self.species)}
        pairs, genes, used, residuals = [], [], set(), []
        for number, row in enumerate(rows, 1):
            if len(row) != len(PAIR_COLUMNS):
                raise ValueError("Exact promoter record layout required")
            index, gene, compartment, pattern, on_name, off_name, clock_index = row
            if (index != number or not isinstance(gene, str) or not gene or gene in genes
                    or type(pattern) is not int or not 0 <= pattern < len(registry["initial_patterns"])
                    or type(clock_index) is not int or not 0 <= clock_index < len(clocks)):
                raise ValueError("Unique ordered promoter records and valid references required")
            clock = clocks[clock_index]
            if len(clock) != len(CLOCK_COLUMNS) or clock[0] != compartment:
                raise ValueError("One consistent source compartment per pair required")
            on_literal, off_literal, q_literal = map(Fraction, clock[1:])
            on, off, volume = map(_finite, (parameters[on_name], parameters[off_name], volumes[compartment]))
            if (min(on_literal, off_literal, q_literal) < 0 or min(on, off) < 0 or volume <= 0
                    or on != float(on_literal) or off != float(off_literal)):
                raise ValueError("Nonnegative unchanged source coefficients and positive volume required")
            if on_literal + off_literal:
                if q_literal <= 0 or volume != float((on_literal + off_literal) / q_literal):
                    raise ValueError("Volume must match the source promoter clock")
            elif q_literal != 0:
                raise ValueError("Zero coefficients require a zero source clock")
            names = ("ag_" + gene, "ig_" + gene)
            if any(name not in positions or name in used for name in names):
                raise ValueError("Every named promoter state must occur exactly once")
            active_index, inactive_index = (positions[name] for name in names)
            a0, i0 = map(float, self._initial[[active_index, inactive_index]])
            if min(a0, i0) < 0:
                raise ValueError("Nonnegative actual promoter initials required")
            kon, koff, v, a, i = map(Fraction.from_float, (on, off, volume, a0, i0))
            total_rate = kon + koff
            residual = kon * i - koff * a
            q = float(total_rate / v)
            if total_rate and (not math.isfinite(q) or q <= 0):
                raise ValueError("Positive promoter clock must be representable")
            delta = float(residual / total_rate) if total_rate else 0.0
            aeq = float((a + i) * kon / total_rate) if total_rate else a0
            ieq = float((a + i) * koff / total_rate) if total_rate else i0
            if not all(math.isfinite(x) for x in (delta, aeq, ieq)):
                raise ValueError("Representable analytic promoter coefficients required")
            pairs.append((active_index, inactive_index, on, off, q, a0, i0, delta, aeq, ieq))
            residuals.append(residual)
            genes.append(gene)
            used.update(names)
        if used != {name for name in self.species if name.startswith(("ag_", "ig_"))}:
            raise ValueError("Registry must cover every supplied promoter coordinate")
        self.pair_genes = tuple(genes)
        self.initial_net_extents = tuple(residuals)
        self._pairs = tuple(pairs)
        self.promoter_indices = tuple(sorted(positions[name] for name in used))
        promoter_set = set(self.promoter_indices)
        self.retained_indices = tuple(i for i in range(len(self.species)) if i not in promoter_set)

    def _pair_values(self, source_time):
        elapsed = _finite(source_time) - self.reference_time
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Source time must be at or after the reference time")
        values = []
        for _, _, on, off, q, a0, i0, delta, aeq, ieq in self._pairs:
            z = q * elapsed
            w, decay = -math.expm1(-z), math.exp(-z)
            if elapsed == 0 or q == 0:
                active, inactive = a0, i0
            elif on == 0:
                active, inactive = a0 * decay, i0 + a0 * w
            elif off == 0:
                active, inactive = a0 + i0 * w, i0 * decay
            elif w <= 0.5:
                active, inactive = a0 + delta * w, i0 - delta * w
            else:
                active, inactive = aeq - delta * decay, ieq + delta * decay
            values.append((active, inactive))
        return values

    def values(self, source_time):
        """Return a fresh float64 promoter vector in original full-state order."""
        by_index = {}
        for pair, (active, inactive) in zip(self._pairs, self._pair_values(source_time)):
            by_index[pair[0]], by_index[pair[1]] = active, inactive
        return np.array([by_index[index] for index in self.promoter_indices], dtype=np.float64)

    def gross_flows(self, source_time):
        """Retain both source gross transfers; these are not molecular costs."""
        flows = np.array([[pair[2] * inactive, pair[3] * active]
                          for pair, (active, inactive) in zip(self._pairs, self._pair_values(source_time))])
        if not np.all(np.isfinite(flows)):
            raise ValueError("Nonfinite gross promoter extent")
        return flows

    def reconstruct(self, source_time, retained):
        full = np.empty(len(self.species), dtype=np.float64)
        full[list(self.retained_indices)] = _vector(retained, len(self.retained_indices))
        full[list(self.promoter_indices)] = self.values(source_time)
        return full

    def project(self, full):
        return _vector(full, len(self.species))[list(self.retained_indices)].copy()


class AnalyticPromoterRHS:
    """Delegate unchanged full kinetics at absolute segment time, then project.

    Initial promoter bits must already match the schedule at segment_start.
    The caller must bind the actual callable/source and its isolation proof;
    matching identifiers and initials alone cannot establish source equivalence.
    The projected pattern describes the fixed-time retained principal Jacobian,
    never a quasi-steady-state Schur complement. No integration is performed.
    """

    def __init__(self, full_rhs, schedule, *, segment_start=0.0):
        self.schedule, self.full_rhs = schedule, full_rhs
        self.segment_start = _finite(segment_start)
        if tuple(full_rhs.species) != schedule.species:
            raise ValueError("Full RHS and schedule species orders differ")
        initial = _vector(full_rhs.initial_state, len(schedule.species))
        expected = schedule.values(self.segment_start)
        actual = initial[list(schedule.promoter_indices)]
        if not np.array_equal(actual.view(np.uint64), expected.view(np.uint64)):
            raise ValueError("Full initial promoter bits differ from the segment schedule")
        pattern = csr_matrix(full_rhs.sparsity, dtype=bool)
        if pattern.shape != (len(initial), len(initial)):
            raise ValueError("Full source sparsity shape required")
        keep = list(schedule.retained_indices)
        self.sparsity = pattern[keep, :][:, keep].copy()
        self.species = tuple(schedule.species[index] for index in keep)
        self.initial_state = schedule.project(initial)
        self.calls = 0

    def __call__(self, local_time, retained):
        local_time = _finite(local_time)
        if local_time < 0:
            raise ValueError("Nonnegative local segment time required")
        source_time = self.segment_start + local_time
        full = self.schedule.reconstruct(source_time, retained)
        derivative = self.full_rhs(source_time, full)
        self.calls += 1
        return self.schedule.project(derivative)
