"""Pure two-coordinate retained-BDF evaluation and exact positivity certificates.

No solver or model is loaded here. The caller supplies the actual retained dense
basis, coordinate scales and context; step endpoints cannot reconstruct that basis.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math

import numpy as np


def _binary64(value, name):
    """Accept finite floating values and integers exactly representable in binary64."""
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is int:
        try:
            converted = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} is not finite binary64") from error
        if not math.isfinite(converted) or int(converted) != value:
            raise ValueError(f"{name} integer is not exactly representable in binary64")
        return converted
    if type(value) is not float:
        raise TypeError(f"{name} must be a real binary64 value, not bool/complex/text")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value  # In particular, preserve the sign bit of an input -0.0.


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be an explicit nonempty string")
    return value


def _values(value, shape, name):
    # Object conversion precedes numeric conversion so mixed lists cannot round
    # an unsafe integer, erase a bool, or discard an imaginary component first.
    array = np.asarray(value, dtype=object)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return tuple(_binary64(item, name) for item in array.flat)


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _nonnegative_output(values, name):
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must remain finite after rounded evaluation")
    if np.any(values < 0):
        raise ValueError(f"{name} is negative after rounded evaluation")
    return values


def _bernstein(power):
    """Exact power-to-Bernstein conversion on [0,1], without degree reduction."""
    degree = len(power) - 1
    return tuple(sum((power[j] * Fraction(math.comb(i, j), math.comb(degree, j))
                      for j in range(i + 1)), Fraction(0))
                 for i in range(degree + 1))


def _bisect_bernstein(coefficients):
    """Exact de Casteljau subdivision at one half; both children keep their degree."""
    row = coefficients
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = tuple((a + b) / 2 for a, b in zip(row, row[1:]))
        left.append(row[0])
        right.append(row[-1])
    return tuple(left), tuple(reversed(right))


def _certificate_coordinate(power, coordinate, max_depth, remaining_nodes):
    coefficients = _bernstein(power)
    report = dict(coordinate=coordinate, status="pass", nodes=0, depth=0,
                  initial_bounds=dict(lower=str(min(coefficients)), upper=str(max(coefficients))),
                  certified_subintervals=0, unresolved_subintervals=0, negative_witness=None)
    pending = [(coefficients, Fraction(0), Fraction(1), 0)]
    while pending:
        if report["nodes"] == remaining_nodes:
            report["unresolved_subintervals"] += len(pending)
            break
        current, lower, upper, depth = pending.pop()
        report["nodes"] += 1
        report["depth"] = max(report["depth"], depth)
        if min(current) >= 0:
            report["certified_subintervals"] += 1
            continue
        left, right = _bisect_bernstein(current)
        midpoint = (lower + upper) / 2
        # A negative Bernstein coefficient is only a bound. Rejection instead
        # needs an exact negative value of the polynomial at a named point.
        witnesses = ((lower, current[0]), (upper, current[-1]), (midpoint, left[-1]))
        negative = next(((u, value) for u, value in witnesses if value < 0), None)
        if negative is not None:
            report["status"] = "rejected"
            report["negative_witness"] = dict(u=str(negative[0]), value=str(negative[1]))
            return report
        if depth == max_depth:
            report["unresolved_subintervals"] += 1
        else:
            # Stack order makes traversal deterministic and left-first.
            pending.append((right, midpoint, upper, depth + 1))
            pending.append((left, lower, midpoint, depth + 1))
    if report["unresolved_subintervals"]:
        report["status"] = "inconclusive"
    return report


@dataclass(frozen=True, init=False)
class DenseStep:
    """One forward BDF dense interval, with immutable binary64 basis and context.

    D has shape (order+1,2), order is 1..5, and denom must be positive for
    the admitted forward-time basis. Coordinates decode as Q/coordinate_scales.
    A provenance tag identifies caller context; it is not an authenticated file graph.
    """

    t_old: float
    t: float
    D: tuple
    t_shift: tuple
    denom: tuple
    coordinate_scales: tuple
    coordinates: tuple
    amount_basis: str
    concentration_unit: str
    clock_unit: str
    provenance: str

    def __init__(self, *, t_old, t, D, t_shift, denom, coordinate_scales,
                 coordinates, amount_basis, concentration_unit, clock_unit, provenance):
        start, end = _binary64(t_old, "t_old"), _binary64(t, "t")
        if not start < end:
            raise ValueError("forward interval requires t_old < t")
        matrix = np.asarray(D, dtype=object)
        if matrix.ndim != 2 or matrix.shape[1] != 2 or not 2 <= matrix.shape[0] <= 6:
            raise ValueError("D must have shape (order+1,2), with order in 1..5")
        order = matrix.shape[0] - 1
        flattened = _values(matrix, (order + 1, 2), "D")
        normalized_D = tuple(tuple(flattened[2*i:2*i+2]) for i in range(order + 1))
        shifts = _values(t_shift, (order,), "t_shift")
        divisors = _values(denom, (order,), "denom")
        scales = _values(coordinate_scales, (2,), "coordinate_scales")
        if any(value <= 0 for value in divisors + scales):
            raise ValueError("forward denom and coordinate_scales must be strictly positive")
        if isinstance(coordinates, str):
            raise ValueError("coordinates must name two distinct coordinates")
        names = tuple(coordinates)
        if len(names) != 2 or len(set(names)) != 2:
            raise ValueError("coordinates must name two distinct coordinates")
        names = tuple(_text(value, "coordinate") for value in names)
        fields = dict(t_old=start, t=end, D=normalized_D, t_shift=shifts, denom=divisors,
                      coordinate_scales=scales, coordinates=names,
                      amount_basis=_text(amount_basis, "amount_basis"),
                      concentration_unit=_text(concentration_unit, "concentration_unit"),
                      clock_unit=_text(clock_unit, "clock_unit"),
                      provenance=_text(provenance, "provenance"))
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    @property
    def order(self):
        return len(self.D) - 1

    def descriptor(self):
        """Portable identity: hexadecimal binary64 strings also retain signed zero."""
        return dict(schema="projected_bdf_step_v1", t_old=self.t_old.hex(), t=self.t.hex(),
                    D=[[value.hex() for value in row] for row in self.D],
                    t_shift=[value.hex() for value in self.t_shift],
                    denom=[value.hex() for value in self.denom],
                    coordinate_scales=[value.hex() for value in self.coordinate_scales],
                    coordinates=list(self.coordinates), amount_basis=self.amount_basis,
                    concentration_unit=self.concentration_unit, clock_unit=self.clock_unit,
                    provenance=self.provenance)

    @property
    def descriptor_sha256(self):
        return _digest(self.descriptor())

    def evaluate_amounts(self, time):
        query = _binary64(time, "query time")
        if not self.t_old <= query <= self.t:
            raise ValueError("query time is outside the retained interval; no extrapolation")
        # This is SciPy 1.17.1 BdfDenseOutput's scalar subtraction/division,
        # cumprod, dot, then in-place D0 addition order. A two-row BLAS operation
        # need not be bit-identical to a full-state BLAS operation.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            basis = np.cumprod((query - np.asarray(self.t_shift)) / np.asarray(self.denom))
            amounts = np.dot(np.asarray(self.D[1:]).T, basis)
            amounts += np.asarray(self.D[0])
        return _nonnegative_output(amounts, "amount coordinates")

    def evaluate_concentrations(self, time):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            concentrations = self.evaluate_amounts(time) / np.asarray(self.coordinate_scales)
        return _nonnegative_output(concentrations, "concentration coordinates")

    def power_coefficients(self):
        """Ideal exact-binary-input amount polynomials in local u=(time-t_old)/(t-t_old)."""
        start, end = Fraction.from_float(self.t_old), Fraction.from_float(self.t)
        powers = [[Fraction.from_float(row) for row in self.D[0]]]
        powers.extend([[Fraction(0), Fraction(0)] for _ in range(self.order)])
        product = [Fraction(1)]
        for index in range(self.order):
            denominator = Fraction.from_float(self.denom[index])
            constant = (start - Fraction.from_float(self.t_shift[index])) / denominator
            linear = (end - start) / denominator
            following = [Fraction(0)] * (len(product) + 1)
            for degree, coefficient in enumerate(product):
                following[degree] += coefficient * constant
                following[degree + 1] += coefficient * linear
            product = following
            for degree, coefficient in enumerate(product):
                for coordinate in range(2):
                    powers[degree][coordinate] += coefficient * Fraction.from_float(self.D[index + 1][coordinate])
        return tuple(tuple(row[coordinate] for row in powers) for coordinate in range(2))

    def certify_nonnegative(self, *, max_depth=12, max_nodes=4096):
        """Bounded sufficient certificate, exact rejection witness, or honest inconclusive.

        Node budget is shared across both coordinates. No negative coefficient or
        failed sufficient test is promoted to a claim that the curve is negative.
        """
        if type(max_depth) is not int or not 0 <= max_depth <= 12:
            raise ValueError("max_depth must be an integer in 0..12")
        if type(max_nodes) is not int or not 1 <= max_nodes <= 4096:
            raise ValueError("max_nodes must be an integer in 1..4096")
        powers = self.power_coefficients()
        coordinate_reports = []
        remaining = max_nodes
        for coordinate, power in zip(self.coordinates, powers):
            report = _certificate_coordinate(power, coordinate, max_depth, remaining)
            coordinate_reports.append(report)
            remaining -= report["nodes"]
        statuses = {report["status"] for report in coordinate_reports}
        status = "rejected" if "rejected" in statuses else ("inconclusive" if "inconclusive" in statuses else "pass")
        certificate = dict(schema="projected_nonnegative_certificate_v1", status=status,
                           descriptor_sha256=self.descriptor_sha256,
                           power_sha256=_digest([[str(value) for value in row] for row in powers]),
                           max_depth=max_depth, max_nodes=max_nodes, coordinates=coordinate_reports)
        certificate["certificate_sha256"] = _digest(certificate)
        return certificate


@dataclass(frozen=True, init=False)
class PiecewiseProjection:
    """Adjacent retained intervals with explicit ownership of shared knots."""

    steps: tuple
    knot_owner: str
    _starts: tuple
    _ends: tuple

    def __init__(self, steps, *, knot_owner):
        retained = tuple(steps)
        if not retained or any(type(item) is not DenseStep for item in retained):
            raise ValueError("steps must be a nonempty sequence of DenseStep objects")
        if knot_owner not in ("left", "right"):
            raise ValueError("knot_owner must be explicitly left or right")
        context_fields = ("coordinate_scales", "coordinates", "amount_basis", "concentration_unit", "clock_unit", "provenance")
        for previous, following in zip(retained, retained[1:]):
            if previous.t != following.t_old:
                raise ValueError("retained intervals must be ordered and exactly adjacent")
            if any(getattr(previous, name) != getattr(following, name) for name in context_fields):
                raise ValueError("piecewise coordinate scales, identities, bases, units and provenance must agree")
        object.__setattr__(self, "steps", retained)
        object.__setattr__(self, "knot_owner", knot_owner)
        object.__setattr__(self, "_starts", tuple(item.t_old for item in retained))
        object.__setattr__(self, "_ends", tuple(item.t for item in retained))

    def step_index(self, time):
        query = _binary64(time, "query time")
        if not self._starts[0] <= query <= self._ends[-1]:
            raise ValueError("query time is outside the retained piecewise domain")
        if self.knot_owner == "left":
            return min(bisect_left(self._ends, query), len(self.steps) - 1)
        return min(bisect_right(self._starts, query) - 1, len(self.steps) - 1)

    def evaluate_amounts(self, time):
        return self.steps[self.step_index(time)].evaluate_amounts(time)

    def evaluate_concentrations(self, time):
        return self.steps[self.step_index(time)].evaluate_concentrations(time)


def native_birth_rate(m, E, *, kappa, Km, source_volume, concentration_unit, clock_unit, provenance):
    """Literal kappa*m*(E/(Km+E))*Vc*1e-9, in mol/source_second.

    m,E,Km are nM; source_volume is litres and kappa is per source_second.
    The clock tag is an operational source coordinate, not physical calibration.
    """
    _text(provenance, "provenance")
    if concentration_unit != "nM" or clock_unit != "source_second":
        raise ValueError("native law requires nM and source_second unit declarations")
    m, E = _binary64(m, "m"), _binary64(E, "E")
    kappa, Km = _binary64(kappa, "kappa"), _binary64(Km, "Km")
    volume = _binary64(source_volume, "source_volume")
    if min(m, E, kappa) < 0 or Km <= 0 or volume <= 0:
        raise ValueError("m,E,kappa must be nonnegative and Km,source_volume strictly positive")
    denominator = Km + E
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("Km+E must be finite and strictly positive")
    occupancy = E / denominator
    value = kappa * m
    for factor in (occupancy, volume, 1e-9):
        if not math.isfinite(value):
            raise ValueError("native law intermediate must remain finite")
        value *= factor
    if not math.isfinite(value) or value < 0:
        raise ValueError("native birth rate must remain finite and nonnegative")
    return value


def concentration_rate_per_minute(q, *, target_volume, rate_clock_unit, provenance):
    """Explicit 60*q/V conversion to M/source_minute, without another nM factor."""
    _text(provenance, "provenance")
    if rate_clock_unit != "source_second":
        raise ValueError("rate clock must be explicitly source_second")
    q, volume = _binary64(q, "q"), _binary64(target_volume, "target_volume")
    if q < 0 or volume <= 0:
        raise ValueError("q must be nonnegative and target_volume strictly positive")
    value = 60.0 * q / volume
    if not math.isfinite(value):
        raise ValueError("concentration rate must remain finite")
    return value
