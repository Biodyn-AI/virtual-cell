"""Sequence-defined translation demand on native human metabolic chemistry.

The new reaction owns the resource extension of one existing expression event.
It consumes native charged tRNAs; native charging pays ATP once. Biomass is
disabled for this conditional production task, which is not a growing-cell fit.
"""

from collections import Counter
from decimal import Context, Decimal, ROUND_CEILING
import math
from numbers import Integral, Real
import re

import cobra
import numpy as np
from cobra.util.array import create_stoichiometric_matrix

# Explicit identities from the pinned Human-GEM/REGP sources, not a name search.
# symbol: free amino acid, charged tRNA, returned tRNA, source amino-acid name.
AA_BINDINGS = {
    'A': ('MAM01307c', 'MAM02335c', 'MAM03063c', 'alanine'),
    'R': ('MAM01365c', 'MAM02340c', 'MAM03064c', 'arginine'),
    'N': ('MAM01369c', 'MAM02341c', 'MAM03065c', 'asparagine'),
    'D': ('MAM01370c', 'MAM02342c', 'MAM03066c', 'aspartate'),
    'C': ('MAM01628c', 'MAM02351c', 'MAM03067c', 'cysteine'),
    'Q': ('MAM01975c', 'MAM02376c', 'MAM03068c', 'glutamine'),
    'E': ('MAM01974c', 'MAM02377c', 'MAM03069c', 'glutamate'),
    'G': ('MAM01986c', 'MAM02006c', 'MAM03070c', 'glycine'),
    'H': ('MAM02125c', 'MAM02380c', 'MAM03071c', 'histidine'),
    'I': ('MAM02184c', 'MAM02401c', 'MAM03072c', 'isoleucine'),
    'L': ('MAM02360c', 'MAM02404c', 'MAM03073c', 'leucine'),
    'K': ('MAM02426c', 'MAM02405c', 'MAM03074c', 'lysine'),
    'M': ('MAM02471c', 'MAM02408c', 'MAM03075c', 'methionine'),
    'F': ('MAM02724c', 'MAM02412c', 'MAM03076c', 'phenylalanine'),
    'P': ('MAM02770c', 'MAM02415c', 'MAM03077c', 'proline'),
    'S': ('MAM02896c', 'MAM02416c', 'MAM03078c', 'serine'),
    'T': ('MAM02993c', 'MAM02419c', 'MAM03079c', 'threonine'),
    'W': ('MAM03089c', 'MAM02420c', 'MAM03080c', 'tryptophan'),
    'Y': ('MAM03101c', 'MAM02421c', 'MAM03081c', 'tyrosine'),
    'V': ('MAM03135c', 'MAM02423c', 'MAM03082c', 'valine'),
}
CURRENCIES = {
    'ATP': ('MAM01371c', 'C10H12N5O13P3', -4),
    'AMP': ('MAM01334c', 'C10H12N5O7P', -2),
    'PPi': ('MAM02759c', 'HO7P2', -3),
    'GTP': ('MAM02034c', 'C10H12N5O14P3', -4),
    'GDP': ('MAM01948c', 'C10H12N5O11P2', -3),
    'Pi': ('MAM02751c', 'HO4P', -2),
    'water': ('MAM02040c', 'H2O', 0),
    'proton': ('MAM02039c', 'H', 1),
}


def mass_flux_from_mol_s(rate: float, *, dry_mass_pg: float) -> float:
    """mol/cell/s to mmol/gDW/h; dry mass is an explicit context parameter."""
    if not math.isfinite(rate) or rate < 0 or not math.isfinite(dry_mass_pg) or dry_mass_pg <= 0:
        raise ValueError('Finite nonnegative amount rate and positive dry mass are required')
    return rate * 3.6e6 / (dry_mass_pg * 1e-12)


def build_protein_task(native, counts: dict, *, label: str):
    """Copy a source network and add one atom/charge-balanced ORF demand.

    This is the charging+elongation lower bound. Scanning, initiation,
    termination, recycling, errors and protein processing costs are not supplied.
    Formula is a formal net peptide token; it does not assert maturation state.
    """
    if (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,40}', label) or not counts
            or any(aa not in AA_BINDINGS or not isinstance(n, Integral) or isinstance(n, bool) or n < 0
                   for aa, n in counts.items())):
        raise ValueError('An explicit label and integer standard-amino-acid composition are required')
    counts = {aa: int(n) for aa, n in counts.items() if n}
    length = sum(counts.values())
    if not 1 <= length <= 100000:
        raise ValueError('A positive bounded ORF composition is required')
    model = native.copy()
    changes = []
    for identifier in ['MAR13082', 'MAR10062']:
        reaction = model.reactions.get_by_id(identifier)
        changes.append({'reaction': identifier, 'old_bounds': list(reaction.bounds), 'new_bounds': [0, 0]})
        reaction.bounds = (0, 0)
    for identifier, formula, charge in CURRENCIES.values():
        metabolite = model.metabolites.get_by_id(identifier)
        if (metabolite.formula != formula or metabolite.charge != charge or metabolite.compartment != 'c'):
            raise ValueError(f'Native currency chemistry differs: {identifier}')
    formula, charge, stoichiometry = Counter(), 0, {}
    for aa, n in counts.items():
        free_id, charged_id, empty_id, name = AA_BINDINGS[aa]
        free, charged, empty = [model.metabolites.get_by_id(key) for key in (free_id, charged_id, empty_id)]
        if (any(m.compartment != 'c' or not m.formula or m.charge is None for m in [free, charged, empty])
                or (free.name and free.name.casefold() != name)):
            raise ValueError(f'Unresolved native amino-acid/tRNA binding: {aa}')
        if any(atom not in {'C', 'H', 'N', 'O', 'S'} or value != int(value)
               for atom, value in free.elements.items()):
            raise ValueError('Formal peptide requires definite CHNOS amino-acid chemistry')
        for atom, value in free.elements.items():
            formula[atom] += n * int(value)
        charge += n * free.charge
        stoichiometry[charged] = -n
        stoichiometry[empty] = n
    formula['H'] -= 2 * (length - 1)
    formula['O'] -= length - 1
    if any(value < 0 for value in formula.values()):
        raise ValueError('Impossible formal peptide formula')
    formula_text = ''.join(atom + (str(formula[atom]) if formula[atom] != 1 else '')
                           for atom in ['C', 'H', 'N', 'O', 'S'] if formula[atom])
    chain_id, reaction_id, port_id = (f'VHC_{label}_chain_c', f'VHC_{label}_translation', f'VHC_{label}_delivery')
    if chain_id in model.metabolites or reaction_id in model.reactions or port_id in model.reactions:
        raise ValueError('A task identifier is already present; do not duplicate synthesis')
    chain = cobra.Metabolite(chain_id, formula=formula_text, charge=charge, compartment='c')
    gtp = 2 * (length - 1)
    for key, coefficient in [('GTP', -gtp), ('GDP', gtp), ('Pi', gtp),
                              ('water', -(gtp + 1)), ('proton', length + gtp)]:
        if coefficient:
            stoichiometry[model.metabolites.get_by_id(CURRENCIES[key][0])] = coefficient
    stoichiometry[chain] = 1
    translation = cobra.Reaction(reaction_id, lower_bound=0, upper_bound=1000)
    translation.add_metabolites(stoichiometry)
    if translation.check_mass_balance():
        raise ValueError(f'New translation chemistry does not balance: {translation.check_mass_balance()}')
    delivery = cobra.Reaction(port_id, lower_bound=0, upper_bound=1000)
    delivery.add_metabolites({chain: -1})
    model.add_reactions([translation, delivery])
    audit = {'label': label, 'residues': length, 'counts': counts, 'formal_formula': formula_text,
             'formal_charge': charge, 'translation_reaction': reaction_id, 'delivery_reaction': port_id,
             'chain_metabolite': chain_id, 'disabled_background': changes,
             'translation_stoichiometry': {m.id: v for m, v in translation.metabolites.items()},
             'mass_charge_imbalance': translation.check_mass_balance(),
             'charging_ATP_per_chain': length, 'elongation_GTP_per_chain': gtp,
             'cost_scope': 'Native charging once plus two GTP per elongation bond; endpoint/scanning/processing costs omitted.'}
    return model, audit


def _primal_quality(matrix, bounds, fluxes):
    residual = np.asarray(matrix @ fluxes).ravel()
    scale = np.maximum(1.0, np.asarray(abs(matrix) @ abs(fluxes)).ravel())
    return {'maximum_balance_residual': float(np.max(np.abs(residual))),
            'maximum_row_scaled_residual': float(np.max(np.abs(residual) / scale)),
            'maximum_bound_violation': float(max(0, np.max(bounds[:, 0] - fluxes), np.max(fluxes - bounds[:, 1])))}


def _quality_passes(quality):
    return all(math.isfinite(value) and value <= 1e-9 for value in quality.values())


def _solve_with_exact_zero_columns(model):
    """Algebraically eliminate fixed-zero fluxes, then lift literal zeros back.

    GLPK can report tiny primal drift even on a [0,0] column. Such drift is
    unacceptable for a zero-birth witness at single-gene scales. Removing those
    columns is exactly the same LP, not projection/clipping of its solution.
    The original operator/order/bounds remain unchanged for full validation.
    """
    ids = [reaction.id for reaction in model.reactions]
    reduced = model.copy()
    eliminated = [reaction.id for reaction in reduced.reactions if reaction.bounds == (0, 0)]
    reduced.remove_reactions(eliminated, remove_orphans=False)
    reduced.solver.configuration.timeout = 60
    reduced.solver.configuration.tolerances.feasibility = 1e-9
    solution = cobra.Model.optimize(reduced, raise_error=False)
    if solution.status == 'optimal':
        solution.fluxes = solution.fluxes.reindex(ids, fill_value=0.0)
    return solution, eliminated


def capacity_endpoints(model, audit: dict, *, objective_scale=1., compute_upper_bound=False) -> dict:
    """Freeze two feasible endpoints of one identical linear production task.

    Tiny native single-gene requests can be below LP feasibility tolerances.
    Solve zero/capacity endpoints at ordinary flux scales, then construct exact
    convex witnesses. No fixed tiny-demand solve is mistaken for a zero rate.
    A positive objective scale changes numerical units only, not the feasible
    set or returned physical task flux. Base/residue-count scaling avoids
    premature dual stopping at large polymer coefficients. The legacy default
    remains1; new protocols must state their scale explicitly. The returned
    capacity is an achieved feasible endpoint, not by itself an exact optimum.
    """
    if isinstance(objective_scale, bool) or not isinstance(objective_scale, Real):
        raise ValueError('A finite positive real objective scale is required')
    try:
        objective_scale = float(objective_scale)
    except (ValueError, OverflowError) as error:
        raise ValueError('A finite positive real objective scale is required') from error
    if not math.isfinite(objective_scale) or objective_scale <= 0:
        raise ValueError('A finite positive real objective scale is required')
    reaction = model.reactions.get_by_id(audit['translation_reaction'])
    model.solver = 'glpk'
    model.solver.configuration.timeout = 60
    model.solver.configuration.tolerances.feasibility = 1e-9
    with model:
        reaction.bounds = (0, 0)
        model.reactions.get_by_id(audit['delivery_reaction']).bounds = (0, 0)
        model.objective = 0
        zero, zero_eliminated = _solve_with_exact_zero_columns(model)
    with model:
        model.objective = {reaction: objective_scale}
        model.objective_direction = 'max'
        maximum, maximum_eliminated = _solve_with_exact_zero_columns(model)
    result = {'zero_status': zero.status, 'capacity_status': maximum.status,
              'capacity': None, 'translation_reaction': reaction.id,
              'delivery_reaction': audit['delivery_reaction'],
              'exact_fixed_zero_elimination': {'zero_endpoint': zero_eliminated,
                                              'capacity_endpoint': maximum_eliminated},
              'maximization_objective_scale': objective_scale,
              'capacity_scope': 'Achieved numerical-feasible endpoint; exact global optimality is not implied by solver status.',
              'certificate_status': 'solver_endpoint_unavailable',
              'quality_thresholds': {'absolute_and_row_scaled_primal': 1e-9,
                                     'positive_capacity_resolution_floor': 1e-7,
                                     'incremental_balance_per_chain': 1e-6}}
    if zero.status != 'optimal' or maximum.status != 'optimal':
        return result
    ids = [r.id for r in model.reactions]
    baseline = zero.fluxes.loc[ids].to_numpy(dtype=float)
    peak = maximum.fluxes.loc[ids].to_numpy(dtype=float)
    capacity = float(peak[ids.index(reaction.id)])
    if capacity < 0 or not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(peak)):
        raise ValueError('Nonphysical/nonfinite endpoint cannot certify demand feasibility')
    matrix = create_stoichiometric_matrix(model, array_type='lil').tocsr()
    bounds = np.asarray([r.bounds for r in model.reactions])
    zero_quality, peak_quality = (_primal_quality(matrix, bounds, values) for values in [baseline, peak])
    result.update({'observed_capacity': capacity, 'zero_quality': zero_quality, 'capacity_quality': peak_quality,
                   'solver_objective_value': float(maximum.objective_value)})
    task_index, port_index = ids.index(reaction.id), ids.index(audit['delivery_reaction'])
    if (not _quality_passes(zero_quality) or not _quality_passes(peak_quality)
            or baseline[task_index] != 0 or baseline[port_index] != 0
            or abs(peak[port_index] - capacity) > 1e-10 * max(capacity, 1e-15)):
        result['certificate_status'] = 'endpoint_quality_rejected'
        return result
    if 0 < capacity <= 1e-7:
        result['certificate_status'] = 'positive_capacity_below_resolution'
        return result
    result.update({'capacity': capacity, 'certificate_status': 'numerical_endpoint_certificate',
                   '_reaction_ids': ids, '_zero_fluxes': baseline, '_capacity_fluxes': peak,
                   '_stoichiometry': matrix, '_bounds': bounds})
    if compute_upper_bound:
        from vhcell.linear_bounds import weak_dual_upper_bound
        prices = maximum.shadow_prices.reindex([item.id for item in model.metabolites]).to_numpy(dtype=float) / objective_scale
        zero_balances = all(item.constraint.lb == item.constraint.ub == 0 for item in model.metabolites)
        if np.all(np.isfinite(prices)) and np.all(np.isfinite(bounds)) and zero_balances:
            objective = np.zeros(len(ids))
            objective[task_index] = 1
            upper = weak_dual_upper_bound(matrix, bounds, objective, prices)
            gap = Context(prec=80, rounding=ROUND_CEILING).subtract(upper, Decimal.from_float(capacity))
            result['weak_dual_upper_bound'] = {'physical_rate_decimal': str(upper),
                'upper_minus_numerical_primal_decimal': str(gap),
                'scope': 'Outward upper bound for the ideal finite-bound Sv=0 LP; the primal endpoint is separately numerical-feasible.'}
        else:
            result['weak_dual_upper_bound'] = {'status': 'unavailable_without_finite_prices_bounds_and_zero_balances'}
    return result


def flux_witness(endpoints: dict, requested: float, *, include_fluxes=True) -> dict:
    """Construct a feasible flux for an admitted request on the frozen operator.

    This is a feasibility witness, not a unique biological flux prediction.
    Infeasibility/solver failure are distinct from a certified zero capacity.
    """
    if not math.isfinite(requested) or requested < 0:
        raise ValueError('Finite nonnegative expression demand is required')
    capacity = endpoints['capacity']
    if capacity is None:
        return {'admitted': False, 'reason': 'no_valid_endpoint_certificate', 'requested': requested}
    if requested > capacity:
        return {'admitted': False, 'reason': 'exceeds_conditional_capacity', 'requested': requested, 'capacity': capacity}
    weight = requested / capacity if capacity else 0.0
    fluxes = (1 - weight) * endpoints['_zero_fluxes'] + weight * endpoints['_capacity_fluxes']
    quality = _primal_quality(endpoints['_stoichiometry'], endpoints['_bounds'], fluxes)
    # Keep the increment separately, avoiding subtraction of two large flux
    # witnesses when the single-gene request is smaller than native LP tolerances.
    increment = weight * (endpoints['_capacity_fluxes'] - endpoints['_zero_fluxes'])
    incremental_error = float(np.max(np.abs(endpoints['_stoichiometry'] @ increment)))
    per_chain_error = incremental_error / requested if requested else 0.0
    task = float(fluxes[endpoints['_reaction_ids'].index(endpoints['translation_reaction'])])
    delivery = float(fluxes[endpoints['_reaction_ids'].index(endpoints['delivery_reaction'])])
    if (not _quality_passes(quality) or not math.isfinite(per_chain_error) or per_chain_error > 1e-6
            or abs(task - requested) > 1e-10 * max(requested, 1e-15)
            or abs(delivery - requested) > 1e-10 * max(requested, 1e-15)):
        return {'admitted': False, 'reason': 'constructed_witness_quality_rejected', 'requested': requested,
                'incremental_balance_per_chain': per_chain_error, **quality}
    result = {'admitted': True, 'requested': requested, 'capacity': capacity,
              'capacity_fraction': weight, 'translation_flux': task,
              'delivery_flux': delivery, 'incremental_balance_per_chain': per_chain_error,
              **quality}
    if include_fluxes:
        result['fluxes'] = dict(zip(endpoints['_reaction_ids'], map(float, fluxes)))
    return result
