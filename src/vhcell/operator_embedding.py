"""Exact zero-column lifting between caller-authenticated linear operators.

No model, optimizer or primary artifact is read here. The caller binds immutable
operators, IDs, bounds and units; matching labels alone do not prove biological
identity. This unit proves a linear embedding, not old-flux feasibility or any
optimality, physical isoform or source-kinetics claim.
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.sparse import issparse


def _real_array(values, dimensions):
    array = np.asarray(values)
    if (array.ndim != dimensions or array.dtype.kind not in "biuf"
            or (array.dtype.kind == "f" and array.dtype.itemsize > 8)
            or not np.isfinite(array).all()):
        raise ValueError("Finite real numeric arrays up to binary64 required")
    return array


def _exact(value):
    # Preserve integer precision and the actual finite binary scalar value.
    return Fraction(value.item() if isinstance(value, np.generic) else value)


def _matrix(matrix):
    """Return shape and exact nonzero entries, without a dense/sorted copy.

    Reject duplicate or unsorted CSR indices BEFORE any coalescing operation.
    Checking the actual index arrays also avoids trusting a stale cached flag.
    Explicit signed zeros are mathematically zero and remain unmodified.
    """
    if issparse(matrix):
        if matrix.format != "csr":
            raise ValueError("Sparse primary operators must already be canonical CSR")
        data = _real_array(matrix.data, 1)
        indices, indptr = np.asarray(matrix.indices), np.asarray(matrix.indptr)
        rows, columns = matrix.shape
        if (indices.ndim != 1 or indptr.ndim != 1 or indices.dtype.kind not in "iu"
                or indptr.dtype.kind not in "iu" or len(data) != len(indices)
                or len(indptr) != rows + 1 or indptr[0] != 0 or indptr[-1] != len(data)
                or np.any(indptr > len(data)) or np.any(indices >= columns)):
            raise ValueError("Valid canonical CSR structure required")
        for row in range(rows):
            start, end = int(indptr[row]), int(indptr[row + 1])
            selected = indices[start:end]
            if start > end or np.any(selected < 0) or np.any(selected[1:] <= selected[:-1]):
                raise ValueError("Canonical CSR must have strictly sorted, unique column indices")

        def entries():
            for row in range(rows):
                for position in range(int(indptr[row]), int(indptr[row + 1])):
                    if data[position] != 0:
                        yield row, int(indices[position]), _exact(data[position])
        return (rows, columns), entries()
    array = _real_array(matrix, 2)

    def entries():
        for (row, column), value in np.ndenumerate(array):
            if value != 0:
                yield row, column, _exact(value)
    return array.shape, entries()


def _ids(values, count):
    if isinstance(values, str):
        raise ValueError("An ordered identifier sequence, not one string, is required")
    values = tuple(values)
    if (len(values) != count or any(not isinstance(v, str) or not v for v in values)
            or len(set(values)) != count):
        raise ValueError("Unique nonempty identifiers in exact operator order required")
    return values


def _bounds(values, count):
    array = _real_array(values, 2)
    if array.shape != (count, 2):
        raise ValueError("One finite lower/upper interval per column required")
    if any(_exact(lower) > _exact(upper) for lower, upper in array):
        raise ValueError("Column lower bounds must not exceed upper bounds")
    return array


@dataclass(frozen=True, init=False)
class OperatorEmbedding:
    """Prove S_new E = R S_old and zero-extension-compatible column bounds.

    R injects old row IDs, E injects old column IDs, and new columns receive zero.
    Consequently an OLD feasible flux has a feasible lift under these SAME
    authenticated operators/bounds. This object does not certify that a supplied
    flux was feasible. Only immutable index tuples/shapes are retained, so caller
    immutability and primary-artifact authentication remain explicit obligations.
    """

    old_shape: tuple
    new_shape: tuple
    row_indices: tuple
    column_indices: tuple
    new_column_indices: tuple

    def __init__(self, old_matrix, old_bounds, old_row_ids, old_column_ids,
                 new_matrix, new_bounds, new_row_ids, new_column_ids):
        old_shape, old_entries = _matrix(old_matrix)
        new_shape, new_entries = _matrix(new_matrix)
        old_rows, old_columns = _ids(old_row_ids, old_shape[0]), _ids(old_column_ids, old_shape[1])
        new_rows, new_columns = _ids(new_row_ids, new_shape[0]), _ids(new_column_ids, new_shape[1])
        row_positions = {name: i for i, name in enumerate(new_rows)}
        column_positions = {name: i for i, name in enumerate(new_columns)}
        try:
            rows = tuple(row_positions[name] for name in old_rows)
            columns = tuple(column_positions[name] for name in old_columns)
        except KeyError as error:
            raise ValueError("Every old row/column ID must inject into the new operator") from error
        old_limits, new_limits = _bounds(old_bounds, old_shape[1]), _bounds(new_bounds, new_shape[1])
        for old_column, new_column in enumerate(columns):
            if any(_exact(a) != _exact(b) for a, b in zip(old_limits[old_column], new_limits[new_column])):
                raise ValueError("Mapped old column bounds must be exactly unchanged")
        old_column_set = set(columns)
        extras = tuple(i for i in range(new_shape[1]) if i not in old_column_set)
        if any(not _exact(new_limits[i, 0]) <= 0 <= _exact(new_limits[i, 1]) for i in extras):
            raise ValueError("Every new-column interval must contain zero")
        expected = {(rows[row], columns[column]): value for row, column, value in old_entries}
        for row, column, value in new_entries:
            if column in old_column_set and value != expected.pop((row, column), Fraction(0)):
                raise ValueError("Exact S_new E = R S_old failed, including new-row zeros")
        if expected:
            raise ValueError("Old nonzero coefficients are missing from the new operator")
        for name, value in (("old_shape", old_shape), ("new_shape", new_shape),
                            ("row_indices", rows), ("column_indices", columns),
                            ("new_column_indices", extras)):
            object.__setattr__(self, name, tuple(value))

    def _old_flux(self, values):
        array = _real_array(values, 1)
        if array.shape != (self.old_shape[1],):
            raise ValueError("One finite old flux vector in old column order required")
        return array

    def lift(self, old_flux):
        """Copy old values/bits to mapped slots; every extra is positive zero."""
        old = self._old_flux(old_flux)
        result = np.zeros(self.new_shape[1], dtype=old.dtype)
        result[list(self.column_indices)] = old
        return result

    def verify_lift(self, old_flux, candidate):
        """Check old-slot bit preservation and mathematical zero extra flows.

        Signed zero extras satisfy the zero-flow condition. The constructor's
        canonical lift itself creates positive zero extras. No primal is solved.
        """
        old, candidate = self._old_flux(old_flux), _real_array(candidate, 1)
        if (candidate.shape != (self.new_shape[1],) or candidate.dtype != old.dtype
                or candidate[list(self.column_indices)].tobytes() != old.tobytes()
                or np.any(candidate[list(self.new_column_indices)] != 0)):
            raise ValueError("Candidate changes old bits or introduces a nonzero new-column flow")
        return True
