"""Isolated normalized ROS feedback equation from Co2024, Figure4a.

This GPL-3.0 derivative retains the equation in imb-lcd/ftw2024 commit
01cab80eb0e365f975962ea4c49fde4f553cd555, calculate_steady_states.m.
It supplies numerical simple-root analysis, not spatial propagation, physical
ROS amounts or a cell-death event law. The source's callback-mutated death
history is deliberately outside this mathematical scalar subsystem.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class ROSParameters:
    """Source scalar defaults; stimulus is the dimensionless source S."""

    basal: float = .1
    decay: float = .26
    positive: float = 1.2
    negative: float = 1.5
    K_positive: float = 1.
    K_negative: float = 2.
    n_positive: int = 3
    n_negative: int = 3
    stimulus: float = 0.

    def __post_init__(self):
        values = [getattr(self, key) for key in ['basal', 'decay', 'positive',
                  'negative', 'K_positive', 'K_negative', 'stimulus']]
        if (any(isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) for value in values)
                or min(values) < 0 or min(self.decay, self.K_positive, self.K_negative) <= 0
                or not 0 <= self.stimulus < 10
                or any(type(value) is not int or not 1 <= value <= 3
                       for value in [self.n_positive, self.n_negative])):
            raise ValueError('Finite nonnegative parameters, positive decay/Hill scales, S<10 and integer Hill exponents1..3 required')


def _nonnegative_array(value):
    if np.iscomplexobj(value):
        raise ValueError('Finite nonnegative real coordinates are required')
    coordinates = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(coordinates)) or np.any(coordinates < 0):
        raise ValueError('Finite nonnegative real coordinates are required')
    return coordinates


def erastin_stimulus(dose):
    """Literal source-code mapping S=10*era/(3+era); no new dose fit."""
    dose = _nonnegative_array(dose)
    return 10*(dose/(3+dose))


def source_stimulus_grid():
    """Current-source sweep, using rational step positions for MATLAB colon grids.

    Floating-point colon implementations need not be bitwise identical; this
    is the declared mathematical input grid, not a native trajectory fixture.
    """
    doses = [0., .15, .3, .6, 1.25, 2.5, 5., 10.]
    return np.unique(np.r_[erastin_stimulus(doses), np.arange(60, 199)/20,
                           np.arange(3, 3001)/1000])


def reaction_rate(state, parameters: ROSParameters):
    """Normalized ROS derivative, with both source feedback terms intact."""
    state = _nonnegative_array(state)
    p = parameters
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            positive_power, negative_power = state**p.n_positive, state**p.n_negative
            return (p.basal-p.decay*state
                    + p.positive*positive_power/(positive_power+p.K_positive**p.n_positive)
                    - state*p.negative/(1+p.stimulus)
                    * p.K_negative**p.n_negative/(negative_power+p.K_negative**p.n_negative))
        except (FloatingPointError, OverflowError) as error:
            raise ValueError('The normalized scalar equation overflowed') from error


def reaction_derivative(state, parameters: ROSParameters):
    """Analytic derivative for conditioning and local scalar stability checks."""
    state = _nonnegative_array(state)
    p = parameters
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            positive_scale, negative_scale = p.K_positive**p.n_positive, p.K_negative**p.n_negative
            positive_denominator = state**p.n_positive+positive_scale
            negative_denominator = state**p.n_negative+negative_scale
            return (-p.decay + p.positive*p.n_positive*positive_scale
                    * state**(p.n_positive-1)/positive_denominator**2
                    - p.negative/(1+p.stimulus)*negative_scale
                    * (negative_scale+(1-p.n_negative)*state**p.n_negative)/negative_denominator**2)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError('The normalized scalar derivative overflowed') from error


def nonnegative_steady_states(parameters: ROSParameters):
    """Numerically resolve the simple nonnegative roots of the source equation.

    The Hill denominators are strictly positive on x>=0. Clearing them gives
    a polynomial of degree at most7, so companion roots enumerate candidates
    without selecting a sampling grid. Each candidate is bracket-refined in
    the original rational equation. For x>(basal+positive)/decay, the RHS is
    negative, providing a finite physical root bound. Near-multiple
    roots fail closed instead of merging branches or claiming exact algebra.
    """
    p = parameters
    upper = (p.basal+p.positive)/p.decay
    if not np.isfinite(upper):
        raise ValueError('Finite physical root bound required')
    if upper == 0:
        return np.array([0.])
    x = Polynomial([0., 1.])
    positive_denominator = x**p.n_positive+p.K_positive**p.n_positive
    negative_denominator = x**p.n_negative+p.K_negative**p.n_negative
    numerator = ((p.basal-p.decay*x)*positive_denominator*negative_denominator
                 + p.positive*x**p.n_positive*negative_denominator
                 - p.negative/(1+p.stimulus)*p.K_negative**p.n_negative*x*positive_denominator)
    if not np.all(np.isfinite(numerator.coef)):
        raise ValueError('Finite polynomial coefficients required')
    candidates = []
    for root in numerator.roots():
        if 0 <= root.real <= upper*(1+1e-10):
            if abs(root.imag) <= 1e-8*(1+abs(root.real)):
                candidates.append(float(root.real))
            elif abs(root.imag) <= 1e-5*(1+abs(root.real)):
                raise ValueError('Near-multiple complex roots are unresolved')
    candidates.sort()
    if not candidates or np.any(np.diff(candidates) <= 1e-7*(1+upper)):
        raise ValueError('Absent or near-multiple root candidates are unresolved')
    roots = []
    for index, candidate in enumerate(candidates):
        left = 0. if index == 0 else (candidates[index-1]+candidate)/2
        right = np.nextafter(upper, np.inf) if index+1 == len(candidates) else (candidate+candidates[index+1])/2
        try:
            root = brentq(lambda value: float(reaction_rate(value, p)), left, right,
                          xtol=1e-13, rtol=8*np.finfo(float).eps)
        except ValueError as error:
            raise ValueError('A candidate lacks a simple-root bracket') from error
        scale = 1+p.basal+p.positive+(p.decay+p.negative)*root
        if abs(float(reaction_rate(root, p))) > 1e-10*scale:
            raise ValueError('Original rational root residual failed')
        if abs(float(reaction_derivative(root, p))) <= 1e-8*(1+p.decay+p.positive/p.K_positive+p.negative):
            raise ValueError('Nonhyperbolic/near-multiple root requires a separate audit')
        roots.append(root)
    return np.asarray(roots)


def source_branches(roots):
    """Reproduce the source's branch ranking and single-root AU=1 mask.

    This naming/masking convention is preserved as a source display rule;
    local stability is independently determined from reaction_derivative.
    """
    roots = _nonnegative_array(roots)
    if roots.ndim != 1 or len(roots) not in [1, 3] or np.any(np.diff(roots) <= 0):
        raise ValueError('The registered source branch convention requires one or three ordered distinct roots')
    if roots[-1]-roots[0] >= 1e-4:
        return {'LSS':float(roots[0]), 'USS':float(roots[1]), 'HSS':float(roots[2]), 'nSS':3}
    low, high = float(roots[0]), float(roots[-1])
    # Native LSS is masked first, then HSS is masked when that LSS<1.
    # For low>1 the intervening NaN comparison is false, retaining HSS.
    return {'LSS':low if low <= 1 else np.nan, 'USS':np.nan,
            'HSS':high if low >= 1 else np.nan, 'nSS':1}


def integrate_scalar(parameters, initial, times, *, method='RK45', rtol=1e-7):
    """Bounded 0D equation integration; no source spatial/death implementation."""
    times = np.asarray(times, dtype=float)
    initial = _nonnegative_array(initial)
    if (initial.ndim != 0 or times.ndim != 1 or not 2 <= len(times) <= 1001
            or not np.all(np.isfinite(times)) or times[0] != 0
            or not np.all(np.diff(times) > 0) or times[-1] > 300
            or method not in ['RK45', 'BDF'] or not np.isfinite(rtol) or not 0 < rtol <= 1e-4):
        raise ValueError('A finite scalar initial value, zero-origin bounded grid and declared solver are required')
    solution = solve_ivp(lambda time, state: reaction_rate(state, parameters),
        (0., times[-1]), [float(initial)], t_eval=times,
        method=method, rtol=rtol, atol=1e-12)
    if (not solution.success or len(solution.t) != len(times)
            or not np.all(np.isfinite(solution.y)) or np.min(solution.y) < -1e-10):
        raise RuntimeError('Finite nonnegative scalar integration failed; no state was clipped')
    return solution.y[0]
