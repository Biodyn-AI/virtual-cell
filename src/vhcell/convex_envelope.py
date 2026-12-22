"""Exact arithmetic for an approximate saved-vertex convex resource envelope.

The caller authenticates operators, units, vertices, capacities and source
ceilings. This module performs no I/O and constructs no model or floating
request witness. Binary64 inputs are interpreted as exact dyadic real numbers.
Nonzero residuals remain nonzero; passing means the registered numerical
tolerances hold uniformly for the ideal-real convex hull, not exact feasibility.
"""
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_array, csr_matrix


MAX_AXES = 162
MAX_ROWS = 10000
MAX_COLUMNS = 20000
MAX_NONZERO = 2000000
CRITERIA = {
    'simplex': Fraction(1),
    'vertex_residual': Fraction(1, 10**9),
    'bound_violation': Fraction(1, 10**9),
    'increment_residual_per_capacity': Fraction(1, 10**6),
    'baseline_task_port': Fraction(0),
    'offaxis_task_port': Fraction(0),
    'own_task_port_relative': Fraction(1, 10**10),
}


def _array(value, shape, name):
    """Require the stored scalar type, rather than silently narrowing inputs."""
    if (not isinstance(value, np.ndarray) or value.dtype != np.dtype('<f8')
            or value.shape != shape or not np.isfinite(value).all()):
        raise ValueError('Finite little-endian binary64 '+name+' with exact shape required')
    return value


def _csr(matrix):
    """Inspect actual CSR storage without sorting, coalescing or conversion."""
    if not isinstance(matrix, (csr_matrix, csr_array)) or len(matrix.shape) != 2:
        raise ValueError('A canonical two-dimensional CSR matrix or array is required')
    rows, columns = matrix.shape
    if not 1 <= rows <= MAX_ROWS or not 1 <= columns <= MAX_COLUMNS:
        raise ValueError('Operator coordinate count exceeds the fixed pure-unit cap')
    coefficients = _array(matrix.data, (len(matrix.data),), 'CSR data')
    indices, pointer = matrix.indices, matrix.indptr
    if (len(coefficients) > MAX_NONZERO or indices.ndim != 1 or pointer.ndim != 1
            or indices.dtype.kind not in 'iu' or pointer.dtype.kind not in 'iu'
            or len(indices) != len(coefficients) or len(pointer) != rows+1
            or pointer[0] != 0 or pointer[-1] != len(coefficients)
            or np.any(pointer < 0) or np.any(pointer > len(coefficients))
            or np.any(pointer[1:] < pointer[:-1])
            or np.any(indices < 0) or np.any(indices >= columns)):
        raise ValueError('Valid bounded CSR pointer and column arrays required')
    for row in range(rows):
        selected = indices[int(pointer[row]):int(pointer[row+1])]
        if np.any(selected[1:] <= selected[:-1]):
            raise ValueError('Actual CSR columns must be strictly sorted and unique')
    return rows, columns


def _coordinates(value, count, columns, name):
    indices = np.asarray(value)
    if (indices.shape != (count,) or indices.dtype.kind not in 'iu'
            or np.any(indices < 0) or np.any(indices >= columns)):
        raise ValueError('Exact integer '+name+' coordinates required')
    result = tuple(map(int, indices))
    if len(set(result)) != count:
        raise ValueError('Distinct '+name+' coordinates required')
    return result


def _dyadic(values):
    """Represent a whole vector as integers divided by one common power of2.

    This is exact even for subnormals. Fractions are deliberately not created
    for every sparse product; only the final maxima need rational reduction.
    """
    ratios = [float(value).as_integer_ratio() for value in values]
    exponent = max((denominator.bit_length()-1 for _, denominator in ratios), default=0)
    integers = [numerator << (exponent-(denominator.bit_length()-1))
                for numerator, denominator in ratios]
    return integers, exponent


def _dot(matrix, coefficients, exponent, vector):
    values, vector_exponent = _dyadic(vector)
    products = []
    for row in range(matrix.shape[0]):
        total = 0
        for position in range(int(matrix.indptr[row]), int(matrix.indptr[row+1])):
            total += coefficients[position]*values[matrix.indices[position]]
        products.append(total)
    return products, exponent+vector_exponent


def _record(*coordinates):
    return {'value': Fraction(0), **dict.fromkeys(coordinates)}


def _update(record, value, **coordinates):
    if value > record['value']:
        record.update(value=value, **coordinates)


def _balance_record(record, residuals, exponent, vertex):
    row = max(range(len(residuals)), key=lambda index: abs(residuals[index]))
    value = Fraction(abs(residuals[row]), 1 << exponent)
    _update(record, value, vertex=vertex, row=row)


def _bounds_record(record, values, bounds, vertex):
    # Binary64 comparisons are exact comparisons of the represented real
    # values. Only violations need a rational subtraction, so none is rounded.
    outside = np.flatnonzero((values < bounds[:, 0]) | (values > bounds[:, 1]))
    for column in outside:
        actual = Fraction.from_float(float(values[column]))
        lower, upper = map(lambda value: Fraction.from_float(float(value)), bounds[column])
        side = 'lower' if actual < lower else 'upper'
        violation = lower-actual if side == 'lower' else actual-upper
        _update(record, violation, vertex=vertex, column=int(column), side=side)


def certify_envelope(S, bounds, baseline, peaks, capacities, Q,
                     task_indices, port_indices, *, expected_axes=162):
    """Audit every vertex and direction, even when its exact ceiling is zero.

    ``Q`` is an ordered list/tuple of nonnegative Fractions in the same units
    as the saved molecule-normalized capacities. The orchestration layer owns
    the exact source mol/s -> mmol/gDW/h conversion and identity binding.

    Invalid storage/domain/shape raises ValueError. Well-formed inputs always
    return all metrics, including when a mathematical acceptance gate fails.
    """
    if type(expected_axes) is not int or not 1 <= expected_axes <= MAX_AXES:
        raise ValueError('A positive axis count within the fixed162-axis cap is required')
    count = expected_axes
    rows, columns = _csr(S)
    bounds = _array(bounds, (columns, 2), 'bounds')
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError('Ordered finite lower/upper column bounds required')
    baseline = _array(baseline, (columns,), 'baseline')
    peaks = _array(peaks, (count, columns), 'pure-axis peaks')
    capacities = _array(capacities, (count,), 'capacities')
    if np.any(capacities <= 0):
        raise ValueError('Every saved pure-axis capacity must be positive, including unused axes')
    if (not isinstance(Q, (tuple, list)) or len(Q) != count
            or any(not isinstance(value, Fraction) or value < 0 for value in Q)):
        raise ValueError('Every exact nonnegative ceiling must be supplied as a Fraction')
    tasks = _coordinates(task_indices, count, columns, 'task')
    ports = _coordinates(port_indices, count, columns, 'port')
    if len(set(tasks+ports)) != 2*count:
        raise ValueError('Task and delivery ports must have disjoint coordinates')
    caps = [Fraction.from_float(float(value)) for value in capacities]
    rho = sum((value/cap for value, cap in zip(Q, caps)), Fraction(0))

    maxima = {
        'vertex_residual': _record('vertex', 'row'),
        'bound_violation': _record('vertex', 'column', 'side'),
        'increment_residual_per_capacity': _record('axis', 'row'),
        'baseline_task_port': _record('axis', 'role'),
        'offaxis_task_port': _record('peak_axis', 'owner_axis', 'role'),
        'own_task_port_relative': _record('axis', 'role'),
    }
    coefficients, coefficient_exponent = _dyadic(S.data)
    base_residual, base_exponent = _dot(S, coefficients, coefficient_exponent, baseline)
    _balance_record(maxima['vertex_residual'], base_residual, base_exponent, 'baseline')
    _bounds_record(maxima['bound_violation'], baseline, bounds, 'baseline')
    for axis, pair in enumerate(zip(tasks, ports)):
        for role, column in zip(('task', 'port'), pair):
            value = abs(Fraction.from_float(float(baseline[column])))
            _update(maxima['baseline_task_port'], value, axis=axis, role=role)

    for axis, (peak, cap) in enumerate(zip(peaks, caps)):
        residual, exponent = _dot(S, coefficients, coefficient_exponent, peak)
        _balance_record(maxima['vertex_residual'], residual, exponent, axis)
        _bounds_record(maxima['bound_violation'], peak, bounds, axis)
        common = max(exponent, base_exponent)
        differences = [(value << (common-exponent))-(zero << (common-base_exponent))
                       for value, zero in zip(residual, base_residual)]
        row = max(range(rows), key=lambda index: abs(differences[index]))
        incremental = Fraction(abs(differences[row]), 1 << common)/cap
        _update(maxima['increment_residual_per_capacity'], incremental, axis=axis, row=row)
        for owner_axis, pair in enumerate(zip(tasks, ports)):
            for role, column in zip(('task', 'port'), pair):
                value = Fraction.from_float(float(peak[column]))
                if owner_axis == axis:
                    _update(maxima['own_task_port_relative'], abs(value-cap)/cap, axis=axis, role=role)
                else:
                    _update(maxima['offaxis_task_port'], abs(value), peak_axis=axis,
                            owner_axis=owner_axis, role=role)

    gates = {'simplex': rho <= CRITERIA['simplex']}
    gates.update({name: record['value'] <= CRITERIA[name] for name, record in maxima.items()})
    return {'schema': 'convex_envelope_v1', 'passed': all(gates.values()), 'rho': str(rho),
        'vertex_count': count+1, 'direction_count': count,
        'criteria': {name: str(value) for name, value in CRITERIA.items()}, 'gates': gates,
        'maxima': {name: {**record, 'value': str(record['value'])} for name, record in maxima.items()},
        'uniform_scope': 'Conditional on all gates: ideal-real convex combinations of stored approximate vertices have the reported uniform absolute balance/bound ceilings and own task/port relative error. No exact feasibility, arbitrary floating-request evaluation enclosure, machine-ODE trajectory enclosure, physical clock, isoform/stock fraction or feedback claim.'}
