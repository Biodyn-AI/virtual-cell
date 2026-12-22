"""One-way, time-dependent protein supply to four identified glycolytic enzymes."""
import numpy as np
from scipy.integrate import solve_ivp

from . import glycolysis_minute_reference_v1 as core
from . import systems_metabolite_context as bath
from .systems_cell import CLOCKS

SYMBOLS = ("HK1", "GPI", "PFKP", "GAPDH")
KNOTS = np.array([t for t in CLOCKS if t <= 100])
TOLERANCES = {"coarse": (1e-10, 1e-13), "fine": (1e-12, 1e-15)}


def inputs(genes, minutes, protein, reference):
    """Align the exact gene axis first, with no aliases or family aggregation."""
    if (genes.ndim != 1 or len(set(genes)) != len(genes) or not np.array_equal(genes, reference)
            or not set(SYMBOLS).issubset(genes) or not np.array_equal(minutes, CLOCKS)
            or protein.shape != (len(CLOCKS), len(genes))
            or not np.isfinite(protein).all() or np.any(protein[0] != 0.)):
        raise ValueError("Invalid source axes, coverage or reference state")
    columns = [genes.tolist().index(symbol) for symbol in SYMBOLS]
    return np.asarray(protein[:len(KNOTS), columns], float)


def arms(drive):
    positive = np.full_like(drive, .125)
    positive[0] = 0.
    return dict(coupled=drive, flat=np.zeros_like(drive), permuted=np.roll(drive, 1, axis=1),
                positive=positive, negative=-positive)


def interpolate(drive, t):
    if not 0 <= t <= KNOTS[-1]:
        raise ValueError("Outside short-time protein support")
    return np.array([np.interp(t, KNOTS, col) for col in drive.T])


def parameters(log2):
    with np.errstate(over="ignore", under="ignore"):
        factors = np.exp2(log2)
    if factors.shape != (4,) or not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Invalid enzyme factors")
    params = core.nominal_parameters()
    for symbol, factor in zip(SYMBOLS, factors, strict=True):
        params[symbol + "_Conc"] *= float(factor)
    return params


def derivative(state, log2, finite):
    return bath.environment(parameters(log2), bath.PHI, 0., (finite, finite))(0., state)


def integrate(grade, *, prepared=None, drive=None, finite=False):
    """Keep 27 concentrations and three meters, of which growth stays identically zero."""
    if prepared is None:
        if drive is not None or finite:
            raise ValueError("Preparation requires an unforced clamped medium")
        stops = [0, 100]
        initial = np.r_[list(core.nominal_initial_state().values()), 0., 0., 0.]
    else:
        if (drive.shape != (len(KNOTS), 4) or np.any(drive[0] != 0.)
                or not np.isfinite(drive).all()):
            raise ValueError("Malformed protein schedule")
        stops = KNOTS
        # The paired exposure starts with the same stocks but fresh exchange meters.
        initial = np.r_[prepared, 0., 0., 0.]
    rtol, atol = TOLERANCES[grade]
    schedule = lambda t: np.zeros(4) if drive is None else interpolate(drive, t)

    # Eliminate only the three invariant effectors from Newton iterations.
    rhs, expand, active = bath.reduce(lambda t, y: derivative(y, schedule(t), finite), initial)

    def jacobian(t, y):
        # Forward differences honor the nonnegative domain at every trial state.
        base = rhs(t, y)
        jac = np.zeros((len(y), len(y)))
        for j in range(24):  # neither exchange nor growth meters affect any rate
            upper = y.copy()
            upper[j] += np.sqrt(np.finfo(float).eps) * max(abs(y[j]), 1e-7)
            jac[:, j] = (rhs(t, upper) - base) / (upper[j] - y[j])
        return jac

    states = [initial]
    for start, stop in zip(stops[:-1], stops[1:], strict=True):
        minutes = np.arange(start + 1, stop + 1, dtype=float)
        solution = solve_ivp(rhs, (start, stop), states[-1][active], method="BDF",
                             first_step=1e-8, t_eval=minutes, jac=jacobian, rtol=rtol, atol=atol)
        if not solution.success or not np.array_equal(solution.t, minutes):
            raise ArithmeticError(f"Incomplete glycolysis interval {start}-{stop} {solution.message}")
        states.extend(expand(y) for y in solution.y.T)
    states = np.stack(states)
    if not np.isfinite(states).all() or states[:, :27].min() < 0:
        raise ArithmeticError("Invalid integrated concentrations")
    rates = np.array([list(core.rates(dict(zip(bath.STATES, row[:27].tolist(), strict=True)),
                                      parameters(schedule(t))).values())
                      for t, row in enumerate(states)])
    return states, rates
