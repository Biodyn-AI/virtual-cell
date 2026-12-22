#!/usr/bin/env python3
"""Frozen six-case regression of the public production RNA endpoint API."""

import argparse
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def quality(matrix, bounds, flux):
    if not np.all(np.isfinite(flux)):
        raise ValueError('Nonfinite physical flux cannot pass endpoint review')
    residual = np.asarray(matrix@flux).ravel()
    scale = np.maximum(1., np.asarray(abs(matrix)@abs(flux)).ravel())
    checked = {'absolute_Sv': float(np.max(abs(residual))),
        'row_scaled_Sv': float(np.max(abs(residual)/scale)),
        'bound_violation': float(max(0, np.max(bounds[:, 0]-flux), np.max(flux-bounds[:, 1])))}
    if any(not math.isfinite(value) or value > 1e-9 for value in checked.values()):
        raise ValueError('Unchanged full primal/bound guards failed')
    return checked


def map_old_peak(old_ids, old_flux, new_ids, rename):
    """Embed retained coordinates; absent columns must carry literal zero."""
    if len(old_ids) != len(old_flux) or len(set(old_ids)) != len(old_ids) or len(set(new_ids)) != len(new_ids):
        raise ValueError('Complete unique old/new reaction coordinates are required')
    index = {identifier: column for column, identifier in enumerate(new_ids)}
    mapped, used = np.zeros(len(new_ids)), set()
    for identifier, value in zip(old_ids, old_flux):
        target = rename.get(identifier, identifier)
        if target not in index:
            if value != 0:
                raise ValueError('A discarded old task has a nonzero flux')
        elif target in used:
            raise ValueError('Old coordinate mapping is not injective')
        else:
            mapped[index[target]] = value
            used.add(target)
    return mapped


def validate_endpoint(endpoint, matrix, bounds, audit, audits, scale, diagnostic):
    """Recompute guards without trusting the API's quality metadata."""
    if (endpoint['zero_status'] != 'optimal' or endpoint['capacity_status'] != 'optimal'
            or endpoint['certificate_status'] != 'numerical_endpoint_certificate'
            or endpoint['capacity'] is None or not math.isfinite(endpoint['capacity'])
            or endpoint['capacity'] <= 1e-7 or endpoint['maximization_objective_scale'] != scale):
        raise ValueError('A resolved positive scaled endpoint certificate is required')
    ids = endpoint['_reaction_ids']
    task, drain = [ids.index(audit[key]) for key in ['translation_reaction', 'delivery_reaction']]
    zero, peak = endpoint['_zero_fluxes'], endpoint['_capacity_fluxes']
    q = float(peak[task])
    controls = [ids.index(item[key]) for item in audits for key in ['translation_reaction', 'delivery_reaction']]
    others = [column for column in controls if column not in [task, drain]]
    zero_quality, peak_quality = [quality(matrix, bounds, values) for values in [zero, peak]]
    raw_objective = endpoint['solver_objective_value']
    if (not math.isfinite(q) or q != endpoint['capacity'] or not np.all(zero[controls] == 0)
            or not np.all(peak[others] == 0) or abs(peak[drain]-q) > 1e-10*abs(q)
            or not math.isfinite(raw_objective) or abs(raw_objective/scale-q) > 1e-10*abs(q)):
        raise ValueError('Physical event, literal-zero or objective normalization guard failed')
    if abs(q-diagnostic['achieved_feasible_transcript_rate']) > 1e-9*abs(q):
        raise ValueError('Production physical endpoint differs from the sealed L-scaled diagnostic')
    upper_field = endpoint.get('weak_dual_upper_bound', {}).get('physical_rate_decimal')
    if upper_field is None:
        raise ValueError('The registered finite-bound zero-balance upper bound is unavailable')
    with localcontext() as context:
        context.prec = 80
        upper = Decimal(upper_field)
        previous_upper = Decimal(diagnostic['physical_unit_weak_dual_upper_decimal'])
        q_decimal = Decimal.from_float(q)
        gap = upper-q_decimal
        if (not upper.is_finite() or not previous_upper.is_finite() or gap < 0
                or gap > Decimal('0.000001')*q_decimal
                or abs(upper-previous_upper) > Decimal('0.000002')*q_decimal):
            raise ValueError('Scaled weak-upper regression guard failed')
        comparison = {'physical_upper_bound_decimal': str(upper),
            'upper_minus_numerical_primal_decimal': str(gap),
            'upper_bound_relative_gap': float(gap/q_decimal),
            'production_upper_minus_private_diagnostic_upper_decimal': str(upper-previous_upper)}
    return {'achieved_physical_transcript_rate': q, 'raw_scaled_objective': raw_objective,
        'objective_divided_by_scale': raw_objective/scale, 'zero_quality': zero_quality,
        'peak_quality': peak_quality, 'all_event_controls_literal_zero': True,
        'physical_rate_minus_private_diagnostic': q-diagnostic['achieved_feasible_transcript_rate'],
        **comparison,
        'scope': 'Achieved endpoint is numerical-feasible under unchanged guards; the outward upper bound concerns the ideal binary-input LP. This is not an exact primal/global-optimum proof.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--recipe-sha', required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT or digest(args.recipe) != args.recipe_sha:
        raise ValueError('Use the project root and exact reviewed recipe')
    recipe = json.loads(args.recipe.read_text())
    if digest(__file__) != recipe['script_sha256']:
        raise ValueError('The reviewed regression executable changed')
    def verify_inputs():
        if any(digest(ROOT/path) != checksum for path, checksum in recipe['input_sha256'].items()):
            raise ValueError('A pinned input or source file changed')
    verify_inputs()
    output = ROOT/recipe['output_directory']
    budget = recipe['maximum_output_bytes']
    def check_disk(extra):
        footprint = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
        if footprint+extra >= recipe['maximum_project_bytes'] or shutil.disk_usage(ROOT).free-extra <= recipe['minimum_free_disk_bytes']:
            raise RuntimeError('Project/free-disk guard failed')
    check_disk(budget)
    sys.path.insert(0, str(ROOT/'src'))
    import cobra
    from cobra.util.array import create_stoichiometric_matrix
    from vhcell.biosynthesis import build_protein_task, capacity_endpoints
    from vhcell.rna_biosynthesis import build_rna_task
    spec = importlib.util.spec_from_file_location('pinned_native_loader', ROOT/'scripts/run_pten_coupling.py')
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    models, medium = loader.load_models()
    prior = json.loads((ROOT/recipe['profile_summary']).read_text())
    old = json.loads((ROOT/recipe['old_joint_summary']).read_text())
    plan = json.loads((ROOT/recipe['profile_plan']).read_text())
    diagnostics = json.loads((ROOT/recipe['private_diagnostic']).read_text())
    output.mkdir(parents=True, exist_ok=False)
    (output/'manifest.json').write_text(json.dumps({'recipe_sha256': args.recipe_sha, **recipe}, indent=2)+'\n')
    records, solver_calls = [], []
    original_optimize = cobra.Model.optimize
    def observed_optimize(model, *arguments, **keywords):
        configuration = model.solver.configuration
        simplex = configuration._smcp
        controls = {'feasibility': float(configuration.tolerances.feasibility),
            **{key: getattr(simplex, key) for key in ['tol_dj', 'tol_piv', 'presolve', 'tm_lim']}}
        if controls != recipe['expected_solver_configuration']:
            raise ValueError('The registered solver configuration changed')
        solution = original_optimize(model, *arguments, **keywords)
        solver_calls.append({'configuration': controls, 'status': solution.status})
        return solution
    started = time.monotonic()
    cobra.Model.optimize = observed_optimize
    try:
        for name in recipe['contexts']:
            union, audits = models[name], []
            for index, reference in enumerate(plan['protein_references']):
                union, audit = build_protein_task(union, reference['amino_acid_counts'], label='SeqPTEN_P'+str(index))
                audits.append({'kind': 'protein', 'reference': reference['reference_id'], **audit})
            for index, reference in enumerate(plan['RNA_cost_references']):
                union, audit = build_rna_task(union, reference['base_counts'], label='SeqPTEN_R'+str(index), compartment='n')
                audits.append({'kind': 'RNA_cost', 'reference': reference['reference_id'],
                    'translation_reaction': audit['polymerization_reaction'], **audit})
            if audits != [item['audit'] for item in prior['metabolism'][name]['tasks']]:
                raise ValueError('Rebuilt reference chemistry differs from the accepted operator')
            ids = [reaction.id for reaction in union.reactions]
            matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr()
            for index in recipe['RNA_task_indices']:
                audit = audits[index]
                diagnostic = next(item for item in diagnostics['records'] if item['context'] == name
                    and item['reference'] == audit['reference'] and item['objective_variant'] == 'incorporated_bases')
                with union:
                    for other_index, other in enumerate(audits):
                        if other_index != index:
                            for key in ['translation_reaction', 'delivery_reaction']:
                                union.reactions.get_by_id(other[key]).bounds = (0, 0)
                    bounds = np.asarray([reaction.bounds for reaction in union.reactions])
                    objective_before = str(union.objective.expression), union.objective.direction
                    before_calls = len(solver_calls)
                    endpoint = capacity_endpoints(union, audit, objective_scale=audit['bases'], compute_upper_bound=True)
                    if (ids != endpoint.get('_reaction_ids') or not np.array_equal(bounds, np.asarray([reaction.bounds for reaction in union.reactions]))
                            or objective_before != (str(union.objective.expression), union.objective.direction)
                            or len(solver_calls)-before_calls != 2):
                        raise ValueError('API changed physical bounds/objective/order or solve accounting')
                    checked = validate_endpoint(endpoint, matrix, bounds, audit, audits, audit['bases'], diagnostic)
                    if index == 3:
                        old_audit = old['metabolism'][name]['tasks'][4]['audit']
                        renamed_coefficients = {audit['polymer_metabolite'] if key == old_audit['polymer_metabolite'] else key: value
                            for key, value in old_audit['polymerization_stoichiometry'].items()}
                        if (renamed_coefficients != audit['polymerization_stoichiometry'] or old_audit['formal_formula'] != audit['formal_formula']
                                or old_audit['formal_charge'] != audit['formal_charge']):
                            raise ValueError('Old/new span chemistry is not equivalent')
                        with np.load(ROOT/recipe['old_span_endpoints'][name]) as archive:
                            rename = {old_audit[key]: audit[key] for key in ['translation_reaction', 'delivery_reaction']}
                            mapped = map_old_peak(archive['ids'].tolist(), archive['peak'], ids, rename)
                        old_quality = quality(matrix, bounds, mapped)
                        old_rate = float(mapped[ids.index(audit['translation_reaction'])])
                        if abs(old_rate-endpoint['capacity']) > 1e-9*abs(old_rate):
                            raise ValueError('Production span rate does not recover the higher retained feasible point')
                        checked['old_span_embedding'] = {'quality': old_quality, 'physical_rate': old_rate,
                            'production_rate_minus_old_feasible_rate': endpoint['capacity']-old_rate, 'optimizer_calls': 0}
                    artifact = output/(name+'_RNA_'+str(index)+'.npz')
                    np.savez_compressed(artifact, ids=np.asarray(ids), zero=endpoint['_zero_fluxes'], peak=endpoint['_capacity_fluxes'])
                    records.append({'context': name, 'reference': audit['reference'], 'objective_scale': audit['bases'],
                        'public_API': 'vhcell.biosynthesis.capacity_endpoints', 'checks': checked,
                        'endpoint_metadata': {key: value for key, value in endpoint.items() if not key.startswith('_')},
                        'artifact': {'path': str(artifact.relative_to(ROOT)), 'bytes': artifact.stat().st_size, 'sha256': digest(artifact)}})
                    print(json.dumps({'context': name, 'reference': audit['reference'], 'physical_rate': endpoint['capacity']}), flush=True)
    finally:
        cobra.Model.optimize = original_optimize
    verify_inputs()
    if len(records) != 6 or len(solver_calls) != 12:
        raise ValueError('Exactly six public API cases/twelve zero+peak solves are required')
    report = {'recipe_sha256': args.recipe_sha, 'records': records, 'solver_calls': solver_calls,
        'source_model_code_and_old_outputs_unchanged': True, 'passed_registered_regression': True,
        'new_ODE_runs': 0, 'biological_parameter_fits': 0, 'Human2_QC_medium': medium,
        'wall_seconds': time.monotonic()-started,
        'scope': 'Production numerical-unit regression only. Physical task bounds and conditional source assumptions are unchanged; no physiological capacity or exact global optimum is claimed.'}
    payload = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if sum(path.stat().st_size for path in output.rglob('*') if path.is_file())+len(payload.encode()) > budget:
        raise RuntimeError('Retained-output budget exceeded')
    check_disk(len(payload.encode()))
    (output/'summary.json').write_text(payload)
    print(json.dumps({'passed': True, 'output': str(output), 'wall_seconds': report['wall_seconds']}), flush=True)


if __name__ == '__main__':
    main()
