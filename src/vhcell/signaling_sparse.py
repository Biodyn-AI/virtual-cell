"""Experimental sparse integration of unchanged, explicitly supported SBML.

RoadRunner supplies its JIT-compiled concentration derivatives. SciPy supplies
the integrator; no biochemical rate law is translated or approximated here.
Rules, events and other unsupported hidden dependencies are rejected rather
than assumed absent when constructing a structural Jacobian sparsity pattern.
"""

from __future__ import annotations

import time

import libsbml
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix, csr_matrix


def _math_nodes(node):
    if node is not None:
        yield node
        for index in range(node.getNumChildren()):
            yield from _math_nodes(node.getChild(index))


def structural_sparsity(sbml: str, state_ids: tuple[str, ...]) -> csr_matrix:
    """Conservatively mark affected species × direct kinetic species names.

    Constant compartment divisors cannot introduce state dependencies. Marking a
    canceled reactant/product dependency is harmless: false-positive entries
    cost work, whereas a false zero would change the finite-difference Jacobian.
    """
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None or any(document.getError(index).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
                            for index in range(document.getNumErrors())):
        raise ValueError("Unreadable or invalid SBML cannot define a sparsity pattern")
    unsupported = []
    for label, count in (("rules", model.getNumRules()), ("events", model.getNumEvents()),
                         ("functions", model.getNumFunctionDefinitions()),
                         ("initial assignments", model.getNumInitialAssignments())):
        if count:
            unsupported.append(label)
    if model.isSetConversionFactor() or any(species.isSetConversionFactor() for species in model.getListOfSpecies()):
        unsupported.append("conversion factors")
    if any(not compartment.getConstant() or not np.isfinite(compartment.getSize()) or compartment.getSize() <= 0
           for compartment in model.getListOfCompartments()):
        unsupported.append("variable/nonpositive compartments")
    if any(species.getHasOnlySubstanceUnits() for species in model.getListOfSpecies()
           if species.getId() in state_ids):
        unsupported.append("amount-only states")
    for reaction in model.getListOfReactions():
        for participant in list(reaction.getListOfReactants()) + list(reaction.getListOfProducts()):
            if (not participant.getConstant() or participant.isSetStoichiometryMath()
                    or not np.isfinite(participant.getStoichiometry())):
                unsupported.append("dynamic/undefined stoichiometry")
        law = reaction.getKineticLaw()
        if law is None or law.getMath() is None:
            unsupported.append("missing kinetic laws")
        else:
            for node in _math_nodes(law.getMath()):
                if node.getType() == libsbml.AST_FUNCTION_DELAY:
                    unsupported.append("delayed rates")
                if node.getType() == libsbml.AST_FUNCTION_RATE_OF:
                    unsupported.append("rateOf hidden dependencies")
    if unsupported:
        raise ValueError("Unsupported SBML semantics: " + ", ".join(sorted(set(unsupported))))
    expected = {species.getId() for species in model.getListOfSpecies()
                if not species.getBoundaryCondition() and not species.getConstant()}
    if len(set(state_ids)) != len(state_ids) or set(state_ids) != expected:
        raise ValueError("RoadRunner state IDs do not match the audited floating species")
    indices = {identifier: index for index, identifier in enumerate(state_ids)}
    row_indices, column_indices = [], []
    for reaction in model.getListOfReactions():
        dependencies = {node.getName() for node in _math_nodes(reaction.getKineticLaw().getMath())
                        if node.isName() and node.getName() in indices}
        affected = {participant.getSpecies()
                    for participant in list(reaction.getListOfReactants()) + list(reaction.getListOfProducts())
                    if participant.getSpecies() in indices and participant.getStoichiometry() != 0}
        for identifier in affected:
            for dependency in dependencies:
                row_indices.append(indices[identifier])
                column_indices.append(indices[dependency])
    return csr_matrix((np.ones(len(row_indices), dtype=bool), (row_indices, column_indices)),
                      shape=(len(state_ids), len(state_ids)), dtype=bool)


class ConcentrationRHS:
    """Serial derivative adapter; state order is the actual JIT model's order."""

    def __init__(self, sbml: str, initial_concentrations: dict[str, float] | None = None):
        import roadrunner

        self.roadrunner = roadrunner.RoadRunner(sbml)
        self.species = tuple(self.roadrunner.model.getFloatingSpeciesIds())
        self.sparsity = structural_sparsity(sbml, self.species)
        for identifier, concentration in (initial_concentrations or {}).items():
            if identifier not in self.species or not np.isfinite(concentration) or concentration < 0:
                raise ValueError(f"Invalid explicit initial concentration: {identifier}")
            self.roadrunner[f"[{identifier}]"] = concentration
        self.initial_state = np.asarray(self.roadrunner.model.getFloatingSpeciesConcentrations(), dtype=float).copy()
        self.calls = 0

    def __call__(self, time_seconds: float, concentrations: np.ndarray) -> np.ndarray:
        self.roadrunner.model.setTime(float(time_seconds))
        self.roadrunner.model.setFloatingSpeciesConcentrations(concentrations)
        self.calls += 1
        # rr.getRatesOfChange() returns AMOUNT/time and would be wrong here.
        return np.asarray(self.roadrunner.model.getFloatingSpeciesConcentrationRates(), dtype=float).copy()


def verify_sparsity(rhs: ConcentrationRHS, state: np.ndarray, time_seconds: float,
                    pattern: csr_matrix, columns: list[int] | None = None) -> dict:
    """Probe finite differences outside the structural pattern at a given state.

    A finite-state check cannot prove global sparsity, especially at zero-valued
    states. It supplements the fail-closed AST audit and is repeated nearby.
    """
    state = np.asarray(state, dtype=float)
    base_rate = rhs(time_seconds, state)
    if not np.all(np.isfinite(base_rate)):
        raise ValueError("Nonfinite baseline derivatives during sparsity verification")
    selected = list(range(len(state))) if columns is None else columns
    pattern = pattern.tocsc()
    violations = []
    violation_count = 0
    maximum_off_pattern_change = 0.0
    for column in selected:
        shifted = state.copy()
        shifted[column] += 1e-6 * max(abs(state[column]), 1.0)
        shifted_rate = rhs(time_seconds, shifted)
        if not np.all(np.isfinite(shifted_rate)):
            raise ValueError(f"Nonfinite perturbed derivatives for {rhs.species[column]}")
        outside = np.ones(len(state), dtype=bool)
        outside[pattern.indices[pattern.indptr[column]:pattern.indptr[column + 1]]] = False
        changes = np.abs(shifted_rate - base_rate)
        if np.any(outside):
            maximum_off_pattern_change = max(maximum_off_pattern_change, float(np.max(changes[outside])))
        unexpected = outside & ~np.isclose(shifted_rate, base_rate, rtol=1e-10, atol=1e-12)
        for row in np.flatnonzero(unexpected):
            violation_count += 1
            if len(violations) < 20:
                violations.append({"state": rhs.species[row], "dependency": rhs.species[column],
                                   "derivative_change": float(changes[row])})
    rhs(time_seconds, state)
    return {"passed": violation_count == 0, "columns_checked": len(selected),
            "violation_count": violation_count, "violations": violations,
            "maximum_off_pattern_derivative_change": maximum_off_pattern_change,
            "difference_tolerance": "1e-10 relative + 1e-12 concentration/time absolute"}


class BoundedSparseJacobian:
    """Fixed forward differences with deterministic disjoint-row coloring.

    Unlike adaptive per-column factors, these perturbations have no accumulated
    history that can grow to infinity on persistently zero sensitivities. The
    scale floor is in the same concentration units as the state (nM natively).
    """

    def __init__(self, rhs, relative_step: float = float(np.sqrt(np.finfo(float).eps)),
                 minimum_scale: float = 1e-4):
        if not np.isfinite(relative_step) or relative_step <= 0 or not np.isfinite(minimum_scale) or minimum_scale <= 0:
            raise ValueError("Finite positive Jacobian perturbation scales are required")
        self.rhs = rhs
        self.relative_step = relative_step
        self.minimum_scale = minimum_scale
        self.pattern = rhs.sparsity.astype(bool).tocsc(copy=True)
        self.pattern.eliminate_zeros()
        row_colors = [set() for _ in range(self.pattern.shape[0])]
        groups = []
        # Columns sharing an affected equation must never be perturbed together.
        for column in np.argsort(-np.diff(self.pattern.indptr), kind="stable"):
            rows = self.pattern.indices[self.pattern.indptr[column]:self.pattern.indptr[column + 1]]
            if len(rows) == 0:
                continue
            unavailable = set().union(*(row_colors[row] for row in rows))
            color = 0
            while color in unavailable:
                color += 1
            if color == len(groups):
                groups.append([])
            groups[color].append(int(column))
            for row in rows:
                row_colors[row].add(color)
        self.groups = [np.asarray(group, dtype=int) for group in groups]

    def __call__(self, time_seconds: float, state: np.ndarray) -> csc_matrix:
        state = np.asarray(state, dtype=float)
        if not np.all(np.isfinite(state)):
            raise ValueError("Nonfinite state cannot define a finite-difference Jacobian")
        base_rate = self.rhs(time_seconds, state)
        steps = self.relative_step * np.maximum(np.abs(state), self.minimum_scale)
        coefficients = np.zeros(self.pattern.nnz)
        for group in self.groups:
            shifted = state.copy()
            shifted[group] += steps[group]
            actual_steps = shifted[group] - state[group]
            if not np.all(np.isfinite(actual_steps)) or np.any(actual_steps == 0):
                raise ValueError("Unrepresentable fixed Jacobian perturbation")
            shifted_rate = self.rhs(time_seconds, shifted)
            for column, step in zip(group, actual_steps):
                start, end = self.pattern.indptr[column:column + 2]
                rows = self.pattern.indices[start:end]
                coefficients[start:end] = (shifted_rate[rows] - base_rate[rows]) / step
        self.rhs(time_seconds, state)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("Nonfinite fixed Jacobian; no values were clipped or regularized")
        return csc_matrix((coefficients, self.pattern.indices, self.pattern.indptr), shape=self.pattern.shape)


def integrate_sparse(rhs: ConcentrationRHS, times: np.ndarray,
                     relative_tolerance: float = 1e-7, absolute_tolerance: float = 1e-12,
                     jacobian_mode: str = "adaptive",
                     jacobian_relative_step: float = float(np.sqrt(np.finfo(float).eps))) -> dict:
    """BDF with sparse finite differences and sparse LU; the ODE remains native."""
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times))
            or times[0] != 0 or not np.all(np.diff(times) > 0)):
        raise ValueError("A one-dimensional increasing finite output grid starting at zero is required")
    started = time.monotonic()
    initial_calls = rhs.calls
    if jacobian_mode == "adaptive":
        jacobian_options = {"jac_sparsity": rhs.sparsity}
        jacobian_callback = None
    elif jacobian_mode == "fixed":
        jacobian_callback = BoundedSparseJacobian(rhs, relative_step=jacobian_relative_step)
        jacobian_options = {"jac": jacobian_callback}
    else:
        raise ValueError("Unknown sparse Jacobian mode")
    solution = solve_ivp(rhs, (times[0], times[-1]), rhs.initial_state.copy(),
                         method="BDF", t_eval=times, rtol=relative_tolerance,
                         atol=absolute_tolerance, vectorized=False, **jacobian_options)
    trajectory = np.column_stack((solution.t, solution.y.T))
    return {"success": bool(solution.success), "message": solution.message,
            "trajectory": trajectory, "columns": ["time_s", *rhs.species],
            "wall_seconds": time.monotonic() - started,
            "nfev": solution.nfev, "njev": solution.njev, "nlu": solution.nlu,
            "actual_rhs_calls": rhs.calls - initial_calls,
            "jacobian_mode": jacobian_mode,
            "fixed_jacobian_relative_step": jacobian_relative_step if jacobian_callback else None,
            "fixed_jacobian_minimum_scale": jacobian_callback.minimum_scale if jacobian_callback else None,
            "fixed_jacobian_color_groups": len(jacobian_callback.groups) if jacobian_callback else None,
            "relative_tolerance": relative_tolerance, "absolute_tolerance": absolute_tolerance,
            "minimum_concentration": float(np.min(solution.y)),
            "all_finite": bool(np.all(np.isfinite(solution.y)))}


def gene_pool_diagnostics(sbml: str, trajectory: np.ndarray, columns: list[str]) -> dict:
    """Audit native ag_/ig_ concentration invariants after proving stoichiometry.

    Names identify native mathematical state pairs only; no cross-model gene
    identity or biological correctness is inferred from this conservation check.
    """
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None:
        raise ValueError("Unreadable SBML for gene-pool diagnostics")
    species = {entry.getId(): entry for entry in model.getListOfSpecies()}
    active = {name[3:] for name in species if name.startswith("ag_")}
    inactive = {name[3:] for name in species if name.startswith("ig_")}
    if not active or active != inactive:
        raise ValueError("Native active/inactive gene-state pairs are incomplete")
    for name in active:
        if species["ag_" + name].getCompartment() != species["ig_" + name].getCompartment():
            raise ValueError(f"Gene-state concentration pool spans different compartments: {name}")
        if "ag_" + name not in columns or "ig_" + name not in columns:
            raise ValueError(f"Gene-state trajectory is missing: {name}")
    for reaction in model.getListOfReactions():
        net = {}
        for sign, participants in ((-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())):
            for participant in participants:
                identifier = participant.getSpecies()
                if identifier.startswith(("ag_", "ig_")):
                    name = identifier[3:]
                    net[name] = net.get(name, 0) + sign * participant.getStoichiometry()
        if any(value != 0 for value in net.values()):
            raise ValueError(f"Native gene pool is not conserved by reaction stoichiometry: {reaction.getId()}")
    maxima = {}
    worst_error, worst_name, worst_time = 0.0, None, None
    max_absolute_drift = 0.0
    for name in sorted(active):
        total = trajectory[:, columns.index("ag_" + name)] + trajectory[:, columns.index("ig_" + name)]
        drift = np.abs(total - total[0])
        normalized = drift / (1e-9 + 1e-7 * np.maximum(np.abs(total[0]), np.abs(total)))
        if not np.all(np.isfinite(normalized)):
            raise ValueError(f"Nonfinite gene pool: {name}")
        index = int(np.argmax(normalized))
        maxima[name] = {"initial_total_nM": float(total[0]),
                        "maximum_absolute_drift_nM": float(np.max(drift)),
                        "maximum_normalized_drift": float(np.max(normalized))}
        max_absolute_drift = max(max_absolute_drift, float(np.max(drift)))
        if normalized[index] > worst_error:
            worst_error, worst_name, worst_time = float(normalized[index]), name, float(trajectory[index, 0])
    return {"passed": worst_error <= 1, "pool_count": len(active),
            "source_stoichiometry_conserves_every_pair": True,
            "maximum_absolute_drift_nM": max_absolute_drift,
            "maximum_normalized_drift": worst_error, "worst_pool": worst_name, "worst_time_s": worst_time,
            "threshold": "1e-7 relative + 1e-9nM absolute", "per_pool": maxima}
