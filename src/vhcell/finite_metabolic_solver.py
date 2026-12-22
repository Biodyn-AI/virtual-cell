"""Preserve biochemical state domains for strict zero-bath glycolysis integrations."""
import numpy as np


def bounded_jacobian(rhs, minimum_scale):
    """Use positive perturbations of fixed relative size, including in silent columns."""
    def jacobian(t, stocks):
        base = rhs(t, stocks)
        perturbations = np.sqrt(np.finfo(float).eps) * np.maximum(abs(stocks), minimum_scale)
        matrix = np.empty((len(stocks), len(stocks)))
        for column, perturbation in enumerate(perturbations):
            trial = stocks.copy()
            trial[column] += perturbation
            matrix[:, column] = (rhs(t, trial) - base) / (trial[column] - stocks[column])
        return matrix
    return jacobian


def solve_zero_glucose(rhs, span, initial, *, glucose_index, solver, **options):
    """Represent the positive intracellular glucose concentration by its log ratio.

    At late times in a zero bath the concentration approaches zero. Absolute
    tolerances in M can permit negative Newton trials for this small coordinate.
    All kinetic evaluations, returned samples and subsequent mass checks use M.
    """
    return _solve_positive_coordinate(rhs, span, initial, glucose_index, solver, **options)


def _solve_positive_coordinate(rhs, span, initial, index, solver, **options):
    """Integrate one strictly positive physical stock as its log ratio to its start."""
    original = np.asarray(initial, dtype=float)
    reference = original[index]
    if not np.isfinite(reference) or reference <= 0 or not options.get("dense_output"):
        raise ValueError("A positive initial concentration and dense output are required")
    transformed = original.copy()
    transformed[index] = 0.

    def decode(encoded):
        values = np.asarray(encoded).copy()
        values[index] = reference * np.exp(values[index])
        return values

    def log_rhs(t, encoded):
        values = decode(encoded)
        if values[index] <= 0 or not np.isfinite(values[index]):
            raise ValueError("Log concentration coordinate cannot represent this trial")
        fluxes = np.array(rhs(t, values), copy=True)
        fluxes[index] /= values[index]
        return fluxes

    # In the dimensionless log coordinate, a small absolute error bounds
    # relative concentration error even when its value is far below a nanomolar.
    absolute_errors = np.array(options["atol"], copy=True)
    absolute_errors[index] = options["rtol"]
    options["atol"] = absolute_errors
    jac = bounded_jacobian(log_rhs, absolute_errors / options["rtol"])
    solution = solver(log_rhs, span, transformed, jac=jac, **options)
    evaluate_log = solution.sol
    solution.sol = lambda t: decode(evaluate_log(t))
    solution.y = decode(solution.y)
    if getattr(solution, "y_events", None) is not None:
        solution.y_events = [decode(rows.T).T if len(rows) else rows for rows in solution.y_events]
    return solution


def solve_until_ntp_reserve(rhs, span, initial, *, ntp_index, solver, positive_index=None, companion_index=None, **options):
    """End accounting when generic NTP or an optional additional currency reaches 1 nM."""
    reserve_M = 1.e-9
    watched = (ntp_index,) if companion_index is None else (ntp_index, companion_index)
    if min(initial[i] for i in watched) <= reserve_M:
        raise ValueError("Initial nucleotide stock must exceed the 1 nM reporting reserve")

    def reserve_crossing(t, stocks):
        return min(stocks[i] for i in watched) - reserve_M

    reserve_crossing.terminal = True
    reserve_crossing.direction = -1

    def trial_rhs(t, stocks):
        # BDF locates the event after a Newton step, which can probe below zero.
        # Extend the derivative at the boundary for those trials only. The
        # returned physical solution ends at the positive event concentration.
        if any(stocks[i] < reserve_M for i in watched):
            stocks = stocks.copy()
            for i in watched:
                stocks[i] = max(stocks[i], reserve_M)
        return rhs(t, stocks)

    if positive_index is not None:
        if positive_index in watched:
            raise ValueError("The event coordinate must remain in concentration units")
        return _solve_positive_coordinate(trial_rhs, span, initial, positive_index, solver,
                                          events=reserve_crossing, **options)
    jac = bounded_jacobian(trial_rhs, options["atol"]/options["rtol"])
    return solver(trial_rhs, span, initial, jac=jac, events=reserve_crossing, **options)
