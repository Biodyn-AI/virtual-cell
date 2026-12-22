"""Conservative inspection and controls for published metabolic models.

These helpers operate on COBRA models. They do not add kinetics, infer a cell
state, or turn a steady-state flux solution into a time-resolved prediction.
"""

from __future__ import annotations

import math
from collections import Counter


def classify_task_status(should_fail: bool, solver_status: str) -> str:
    """Distinguish expected infeasibility from an inconclusive solver failure."""
    if solver_status not in {"optimal", "infeasible"}:
        return "indeterminate"
    feasible = solver_status == "optimal"
    return "passed" if feasible != should_fail else "failed"


def cap_uptake(reaction, maximum: float) -> None:
    """Tighten a single-metabolite boundary's inward flux without opening it.

    Most exchanges consume their extracellular metabolite at positive flux,
    making negative flux uptake. Explicit stoichiometric direction also handles
    reversed exchanges. ``maximum`` is in reaction-flux units, not concentration.
    """
    if maximum < 0 or not math.isfinite(maximum):
        raise ValueError("The uptake cap must be finite and nonnegative.")
    if len(reaction.metabolites) != 1:
        raise ValueError(f"{reaction.id} is not a single-metabolite boundary.")
    coefficient = next(iter(reaction.metabolites.values()))
    if coefficient < 0:
        lower = max(reaction.lower_bound, -maximum)
        if lower > reaction.upper_bound:
            # An obligatory measured uptake cannot be closed by assigning an
            # invalid bound pair. Retain its bounds and add the contradictory
            # intervention explicitly so the solver reports infeasibility.
            model = reaction.model
            if model is None:
                raise ValueError("A contradictory uptake cap needs an attached model.")
            model.add_cons_vars(model.problem.Constraint(reaction.flux_expression, lb=lower))
        else:
            reaction.lower_bound = lower
    elif coefficient > 0:
        upper = min(reaction.upper_bound, maximum)
        if upper < reaction.lower_bound:
            model = reaction.model
            if model is None:
                raise ValueError("A contradictory uptake cap needs an attached model.")
            model.add_cons_vars(model.problem.Constraint(reaction.flux_expression, ub=upper))
        else:
            reaction.upper_bound = upper
    else:
        raise ValueError(f"{reaction.id} has a zero boundary coefficient.")


def close_uptakes(model) -> None:
    """Close every boundary source, including sinks, while retaining secretion."""
    for reaction in model.boundary:
        cap_uptake(reaction, 0)


def matching_exchanges(model, names: tuple[str, ...]) -> list:
    """Find extracellular boundaries by exact metabolite names, never substrings."""
    wanted = {name.casefold() for name in names}
    matches = []
    for reaction in model.boundary:
        metabolite = next(iter(reaction.metabolites))
        if metabolite.compartment in {"e", "s"} and metabolite.name.casefold() in wanted:
            matches.append(reaction)
    return sorted(matches, key=lambda reaction: reaction.id)


def optimization_summary(model) -> dict:
    """Return status and objective; infeasibility is not encoded as zero growth."""
    solution = model.optimize(raise_error=False)
    objective = solution.objective_value
    return {
        "status": solution.status,
        "objective": float(objective) if solution.status == "optimal" and objective is not None and math.isfinite(objective) else None,
    }


def objective_interval(model) -> dict:
    """Compute feasible objective endpoints, restoring the original direction."""
    with model:
        model.objective_direction = "min"
        minimum = optimization_summary(model)
        model.objective_direction = "max"
        maximum = optimization_summary(model)
    return {"minimum": minimum, "maximum": maximum}


def objective_matches_reference(summary: dict, reference: float, *, absolute_tolerance: float) -> bool:
    """Gate a numerical regression on status and the published reference precision."""
    value = summary.get("objective")
    return (summary.get("status") == "optimal" and value is not None and math.isfinite(value)
            and math.isclose(value, reference, rel_tol=0, abs_tol=absolute_tolerance))


def structural_report(model) -> dict:
    """Report imported model structure without treating mass balance as accuracy."""
    mass_imbalances = []
    uncheckable = []
    checked = 0
    for reaction in model.reactions:
        if reaction.boundary or "biomass" in f"{reaction.id} {reaction.name}".casefold():
            continue
        checked += 1
        missing_annotations = [metabolite.id for metabolite in reaction.metabolites
                               if not (metabolite.formula or "").strip() or metabolite.charge is None]
        if missing_annotations:
            uncheckable.append({"reaction": reaction.id,
                                "reason": "Missing formula or charge annotation: " + ", ".join(sorted(missing_annotations))})
            continue
        try:
            imbalance = reaction.check_mass_balance()
        except (TypeError, ValueError) as error:
            uncheckable.append({"reaction": reaction.id, "reason": str(error)})
            continue
        if imbalance:
            mass_imbalances.append({"reaction": reaction.id, "imbalance": imbalance})
    return {
        "model_id": model.id,
        "reactions": len(model.reactions),
        "metabolites": len(model.metabolites),
        "genes": len(model.genes),
        "compartments": dict(model.compartments),
        "compartment_metabolite_counts": dict(Counter(m.compartment for m in model.metabolites)),
        "boundary_reactions": len(model.boundary),
        "empty_reactions": [r.id for r in model.reactions if not r.metabolites],
        "invalid_bounds": [r.id for r in model.reactions if r.lower_bound > r.upper_bound],
        "objective_reactions": {r.id: float(r.objective_coefficient) for r in model.reactions if r.objective_coefficient},
        "mass_balance": {
            "checked": checked,
            "unbalanced_count": len(mass_imbalances),
            "unbalanced_examples": mass_imbalances[:20],
            "uncheckable_count": len(uncheckable),
            "uncheckable_examples": uncheckable[:20],
            "interpretation": "Boundary and biomass reactions excluded; pseudo-pool chemistry may still be unbalanced. Findings are reported without modifying upstream models.",
        },
    }


def perturbation_controls(
    model,
    gene_symbols: tuple[str, ...] = ("GPI", "GAPDH", "CS"),
    *,
    gene_id_map: dict[str, str] | None = None,
) -> dict:
    """Run mathematical and mechanism controls; these are not biological validation."""
    baseline = optimization_summary(model)
    controls = {"baseline": baseline}
    for label, names in {"glucose_uptake_closed": ("glucose", "D-glucose"), "oxygen_uptake_closed": ("O2", "oxygen")}.items():
        matches = matching_exchanges(model, names)
        if not matches:
            controls[label] = {"status": "not_run", "reason": "No unambiguous exact extracellular metabolite name matched."}
            continue
        with model:
            for reaction in matches:
                cap_uptake(reaction, 0)
            controls[label] = {**optimization_summary(model), "reactions": [r.id for r in matches]}
    with model:
        close_uptakes(model)
        controls["all_uptake_closed"] = optimization_summary(model)
    for symbol in gene_symbols:
        stable_id = (gene_id_map or {}).get(symbol, symbol)
        matches = [gene for gene in model.genes if gene.name.casefold() == symbol.casefold() or gene.id == stable_id]
        if len(matches) != 1:
            controls[f"knockout_{symbol}"] = {"status": "not_run", "reason": f"Expected one matching gene, found {len(matches)}."}
            continue
        with model:
            matches[0].knock_out()
            controls[f"knockout_{symbol}"] = {**optimization_summary(model), "gene": matches[0].id}
    return controls


def closed_system_atp_check(model, reaction_id: str = "MAR03964") -> dict:
    """Check ATP hydrolysis capacity with boundary fluxes fixed to zero.

    This is an energy-loop diagnostic, not an ATP production-rate prediction.
    Do not interpret an infeasible constrained context as evidence of no loop.
    """
    if reaction_id not in model.reactions:
        return {"status": "not_run", "reason": f"Upstream ATP hydrolysis reaction {reaction_id} is absent."}
    with model:
        for reaction in model.boundary:
            reaction.bounds = (0, 0)
        model.objective = model.reactions.get_by_id(reaction_id)
        model.objective_direction = "max"
        result = optimization_summary(model)
    return {**result, "reaction": reaction_id, "interpretation": "Positive feasible ATP hydrolysis without boundary flux indicates a potential energy-generating cycle requiring investigation."}
