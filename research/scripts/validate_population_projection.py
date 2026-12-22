"""Validate a fixed-population projection using derivatives, never integration.

Candidates are rebuilt in memory. Engine vectors are aligned by actual IDs;
amount rates (nmol/s) and concentration rates (nM/s) are kept distinct.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import libsbml
import numpy as np
import roadrunner

from vhcell.population_projection import (
    extracellular_amounts, project_native_population, project_population,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = 'models/population_projection_derivative_protocol_v1.json'
BASE_SHA256 = '6506ef4a53aed309d8173f129d79d217694e37c1704787d7d7a0e91ea3ab3557'
REVIEW = 'results/population_projection_prelaunch_independent_review_v1.json'
REVIEW_SHA256 = 'b4086ed07fd2e2b1f5a6419db986f7cfb4cc21e68baaf8d4ca8170cff2cd68d7'
DRIVER = 'scripts/validate_population_projection.py'
TESTS = 'tests/test_population_projection_run.py'


def digest(content):
    return hashlib.sha256(content).hexdigest()


def project_path(name):
    path = ROOT/name
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError('Project paths must remain inside the project without symlink aliases')
    return path


def authenticate(pins):
    for name, expected in pins.items():
        path = project_path(name)
        if not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f'Input authentication failed: {name}')


def source_layout(sbml):
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None:
        raise ValueError('Readable source model required')
    species = [item.getId() for item in model.getListOfSpecies()]
    reactions = [item.getId() for item in model.getListOfReactions()]
    external = [item.getId() for item in model.getListOfSpecies()
                if item.getCompartment() == 'Extracellular']
    volumes = np.array([model.getCompartment(item.getCompartment()).getSize()
                        for item in model.getListOfSpecies()])
    matrix = np.zeros((len(external), len(reactions)))
    row = {name: index for index, name in enumerate(external)}
    # Sum repeated references rather than assuming one reference per species.
    for column, reaction in enumerate(model.getListOfReactions()):
        for sign, references in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
            for reference in references:
                if reference.getSpecies() in row:
                    matrix[row[reference.getSpecies()], column] += sign*reference.getStoichiometry()
    return species, reactions, external, volumes, matrix


def vector(value, size, label):
    array = np.asarray(value, dtype=float).copy()
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f'Finite correctly sized {label} vector required')
    return array


def capture(engine, species, reactions, concentrations, at_time):
    actual_species = list(engine.model.getFloatingSpeciesIds())
    actual_reactions = list(engine.model.getReactionIds())
    if (len(set(actual_species)) != len(species) or set(actual_species) != set(species)
            or len(set(actual_reactions)) != len(reactions) or set(actual_reactions) != set(reactions)
            or set(concentrations) != set(species)):
        raise ValueError('Exact floating-species, concentration and reaction inventories required')
    requested = vector([concentrations[name] for name in actual_species], len(species), 'concentration')
    if np.any(requested < 0) or not math.isfinite(at_time):
        raise ValueError('Nonnegative concentrations and finite time required')
    engine.model.setFloatingSpeciesConcentrations(requested)
    engine.model.setTime(float(at_time))
    species_order = [actual_species.index(name) for name in species]
    reaction_order = [actual_reactions.index(name) for name in reactions]
    readings = {
        'concentrations': engine.model.getFloatingSpeciesConcentrations(),
        'amounts': engine.model.getFloatingSpeciesAmounts(),
        'concentration_rates': engine.model.getFloatingSpeciesConcentrationRates(),
        'amount_rates': engine.getRatesOfChange(),
    }
    snapshot = {name: vector(value, len(species), name)[species_order] for name, value in readings.items()}
    snapshot['reaction_rates'] = vector(engine.model.getReactionRates(), len(reactions), 'reaction rates')[reaction_order]
    return snapshot


def relative_error(actual, expected, absolute=1e-40, relative=1e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    denominator = absolute + relative*np.maximum(np.abs(actual), np.abs(expected))
    difference = np.abs(actual-expected)
    ratios = np.divide(difference, denominator, out=np.zeros_like(difference), where=denominator != 0)
    ratios[(denominator == 0) & (difference != 0)] = np.inf
    return float(np.max(ratios, initial=0))


def balance_error(amount_derivative_mol_s, reaction_terms_mol_s):
    terms = np.asarray(reaction_terms_mol_s, dtype=float)
    actual = np.asarray(amount_derivative_mol_s, dtype=float)
    if terms.ndim != 2 or actual.shape != (terms.shape[0],) or not np.all(np.isfinite(terms)) or not np.all(np.isfinite(actual)):
        raise ValueError('Finite aligned amount derivatives and individual reaction terms required')
    denominator = 1e-40 + 1e-12*np.maximum(np.sum(np.abs(terms), axis=1), np.abs(actual))
    return float(np.max(np.abs(actual-np.sum(terms, axis=1))/denominator, initial=0))


def bitwise(first, second):
    return first.shape == second.shape and first.tobytes() == second.tobytes()


def check_control(reference, candidate, control, species, external, source_volumes, matrix):
    for snapshot in [reference, candidate]:
        for name in ['concentrations', 'amounts', 'concentration_rates', 'amount_rates']:
            vector(snapshot[name], len(species), name)
        vector(snapshot['reaction_rates'], matrix.shape[1], 'reaction rates')
    if not bitwise(reference['concentrations'], candidate['concentrations']):
        raise ValueError('Identical actual fixed concentrations are required across contexts')
    context = control['context']
    external_indices = [species.index(name) for name in external]
    nonexternal_indices = [index for index, name in enumerate(species) if name not in external]
    volumes = source_volumes.copy()
    volumes[external_indices] = context['effective_extracellular_volume_litre']
    concentrations = candidate['concentrations'][external_indices]
    amounts = extracellular_amounts(dict(zip(external, concentrations)), context)
    allocated = np.array([amounts['per_cell_allocated_mol'][name] for name in external])
    well = np.array([amounts['shared_well_mol'][name] for name in external])
    cells = context['cells']
    terms = matrix*candidate['reaction_rates'][None, :]*1e-9
    external_derivative = candidate['concentration_rates'][external_indices]
    errors = {
        'all_percell_reaction_extents': relative_error(candidate['reaction_rates'], reference['reaction_rates']),
        'nonexternal_concentration_RHS': relative_error(candidate['concentration_rates'][nonexternal_indices], reference['concentration_rates'][nonexternal_indices]),
        'external_concentration_RHS_scale': relative_error(external_derivative, reference['concentration_rates'][external_indices]*control['expected_external_RHS_relative_scale']),
        'all_percell_amount_RHS': relative_error(candidate['amount_rates'], reference['amount_rates']),
        'amount_concentration_RHS_API_identity': relative_error(candidate['amount_rates'], volumes*candidate['concentration_rates']),
        'allocated_external_balance': balance_error(context['effective_extracellular_volume_litre']*external_derivative*1e-9, terms),
        'true_well_external_balance': balance_error(context['medium_volume_litre']*external_derivative*1e-9, cells*terms),
        'engine_allocated_external_amount': relative_error(candidate['amounts'][external_indices]*1e-9, allocated, 0, 1e-13),
        'shared_well_equals_N_allocations': relative_error(cells*allocated, well, 0, 1e-13),
        'allocated_amount_relative_scale': relative_error(candidate['amounts'][external_indices], reference['amounts'][external_indices]*control['expected_allocated_external_amount_relative_scale'], 0, 1e-13),
        'true_well_amount_relative_scale': relative_error(well, reference['amounts'][external_indices]*1e-9*control['expected_true_well_external_amount_relative_scale'], 0, 1e-13),
    }
    flags = {
        'identical_actual_fixed_concentrations': True,
        'bitwise_equal_percell_reaction_extents': bitwise(candidate['reaction_rates'], reference['reaction_rates']),
        'bitwise_equal_nonexternal_concentration_RHS': bitwise(candidate['concentration_rates'][nonexternal_indices], reference['concentration_rates'][nonexternal_indices]),
        'bitwise_equal_all_concentration_RHS': bitwise(candidate['concentration_rates'], reference['concentration_rates']),
        'bitwise_equal_percell_amount_RHS': bitwise(candidate['amount_rates'], reference['amount_rates']),
    }
    if any(not math.isfinite(error) or error > 1 for error in errors.values()):
        raise ValueError(f'Population derivative/amount check failed: {errors}')
    if context['candidate_sha256'] == context['source_sha256'] and not all(flags.values()):
        raise ValueError('Byte-identical source contexts require bitwise-identical per-cell outputs')
    return {'context': context, 'maximum_normalized_errors': errors, **flags, 'passed': True}


def array_receipt(snapshot, species, reactions):
    return {name: {'sha256': digest(np.asarray(array, dtype='<f8').tobytes()),
                   'shape': list(array.shape), 'dtype': 'little-endian float64',
                   'ordered_IDs_sha256': digest(json.dumps(reactions if name == 'reaction_rates' else species).encode())}
            for name, array in snapshot.items()}


def evaluate_controls(source, controls, concentrations, at_time, *, native_profile=True):
    factory = project_native_population if native_profile else project_population
    prepared = []
    # Authenticate every candidate before constructing even the first engine.
    for control in controls:
        context = control['context']
        candidate, rebuilt = factory(source, cells=context['cells'], medium_volume_litre=context['medium_volume_litre'])
        if rebuilt != context:
            raise ValueError('Rebuilt candidate context does not match the reviewed metadata')
        prepared.append((control, candidate))
    if not prepared or prepared[0][0]['context']['candidate_sha256'] != digest(source.encode()):
        raise ValueError('First control must be the exact source density')
    species, reactions, external, volumes, matrix = source_layout(source)
    engines, reports, reference = {}, {}, None
    for control, candidate in prepared:
        candidate_hash = control['context']['candidate_sha256']
        if candidate_hash not in engines:
            engines[candidate_hash] = roadrunner.RoadRunner(candidate)
        # Equal-density contexts reuse the compiled source, but reread their
        # fixed-state derivatives so bitwise agreement is checked, not assumed.
        snapshot = capture(engines[candidate_hash], species, reactions, concentrations, at_time)
        if reference is None:
            reference = snapshot
        reports[control['name']] = check_control(reference, snapshot, control, species, external, volumes, matrix)
        reports[control['name']]['array_receipts'] = array_receipt(snapshot, species, reactions)
    return {'passed': True, 'controls': reports, 'unique_models_built': len(engines),
            'native_dimensions': {'species': len(species), 'reactions': len(reactions),
                                  'external': len(external), 'nonexternal': len(species)-len(external)},
            'new_ODE_integrations': 0, 'new_LP_optimizations': 0,
            'candidate_XML_files_retained': False, 'experimental_or_physiological_validation': False}


def resource_usage(resources):
    visible = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    if (visible + resources['current_phase_reserved_future_bytes'] > resources['maximum_project_path_visible_bytes']
            or free < resources['minimum_filesystem_free_bytes']):
        raise ValueError('Project/free-space resource guard failed')
    return {'project_path_visible_bytes': visible, 'filesystem_free_bytes': free}


def base_protocol():
    authenticate({BASE: BASE_SHA256, REVIEW: REVIEW_SHA256})
    base = json.loads(project_path(BASE).read_text())
    authenticate(base['input_sha256'])
    if json.loads(project_path(REVIEW).read_text()).get('passed_for_derivative_only_protocol') is not True:
        raise ValueError('Independent helper review is required')
    return base


def validate_registration(plan, base):
    preserved = deepcopy(plan)
    for key in ['schema_version', 'registered_utc', 'input_sha256']:
        preserved[key] = base[key]
    preserved.pop('driver_registration', None)
    if preserved != base or plan.get('schema_version') != 2:
        raise ValueError('The registered source physics, controls and criteria must preserve protocol v1')
    added = {BASE, REVIEW, DRIVER, TESTS}
    if (set(plan['input_sha256']) != set(base['input_sha256']) | added
            or any(plan['input_sha256'][name] != value for name, value in base['input_sha256'].items())
            or plan.get('driver_registration', {}).get('driver') != DRIVER
            or plan['driver_registration'].get('tests') != TESTS
            or plan['driver_registration'].get('parent_protocol') != BASE):
        raise ValueError('Exact inherited and driver dependency pins required')


def prepare(output):
    base = base_protocol()
    plan = deepcopy(base)
    plan['schema_version'] = 2
    plan['registered_utc'] = datetime.now(timezone.utc).isoformat()
    plan['input_sha256'].update({BASE: BASE_SHA256, REVIEW: REVIEW_SHA256,
                                DRIVER: digest(project_path(DRIVER).read_bytes()), TESTS: digest(project_path(TESTS).read_bytes())})
    plan['driver_registration'] = {
        'driver': DRIVER, 'tests': TESTS, 'parent_protocol': BASE,
        'preparation_resources': resource_usage(base['resources']),
        'test_command': '.venv/bin/python scripts/run_python.py -m pytest -q tests/test_population_projection.py tests/test_population_projection_run.py',
        'test_first_history': 'Missing-driver collection failure preceded implementation; toy derivative fixtures only.',
        'execution_gate': 'Root authorization after independent driver and protocol review; no native engine was constructed during preparation.',
    }
    target = project_path(output)
    with target.open('x') as stream:
        json.dump(plan, stream, indent=2, allow_nan=False); stream.write('\n')
    return {'protocol': output, 'sha256': digest(target.read_bytes()), 'native_engine_evaluations': 0}


def run(protocol, protocol_sha, output):
    started = time.monotonic()
    authenticate({protocol: protocol_sha})
    plan = json.loads(project_path(protocol).read_text())
    base = base_protocol()
    validate_registration(plan, base)
    authenticate(plan['input_sha256'])
    before = resource_usage(plan['resources'])
    destination = project_path(output)
    if destination.exists():
        raise ValueError('A fresh output directory is required')
    allowed = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(allowed)})
    source = project_path(plan['source']).read_text()
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    concentrations = {item.getId(): item.getInitialConcentration() for item in model.getListOfSpecies()}
    concentrations.update(plan['fixed_concentration_input']['ligand_initial_override_nM'])
    checked = evaluate_controls(source, plan['controls'], concentrations, plan['fixed_concentration_input']['time_seconds'])
    dimensions = plan['native_dimensions']
    if checked['native_dimensions'] != {'species': dimensions['all_species'], 'reactions': dimensions['reaction_extents'],
            'external': dimensions['external_concentration_derivative_rows'], 'nonexternal': dimensions['nonexternal_concentration_derivative_rows']}:
        raise ValueError('Native dimensions differ from the registered inventory')
    authenticate(plan['input_sha256']); authenticate({protocol: protocol_sha})
    summary = {**checked, 'protocol': protocol, 'protocol_sha256': protocol_sha,
               'input_sha256': plan['input_sha256'], 'resources_before': before,
               'CPU_affinity': sorted(os.sched_getaffinity(0)), 'elapsed_seconds': time.monotonic()-started,
               'roadrunner_version': roadrunner.__version__, 'libsbml_version': libsbml.getLibSBMLDottedVersion(),
               'fixed_state_input_sha256': digest(json.dumps(concentrations, sort_keys=True).encode())}
    summary['resources_after_evaluation'] = resource_usage(plan['resources'])
    encoded = (json.dumps(summary, indent=2, allow_nan=False)+'\n').encode()
    if len(encoded) > plan['resources']['maximum_output_bytes']:
        raise ValueError('Compact output budget exceeded')
    destination.mkdir()
    with (destination/'summary.json').open('xb') as stream:
        stream.write(encoded)
    resource_usage(plan['resources'])
    return {'passed': True, 'summary': str((destination/'summary.json').relative_to(ROOT)), 'sha256': digest(encoded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    preparation = subparsers.add_parser('prepare'); preparation.add_argument('--output', required=True)
    execution = subparsers.add_parser('run')
    for flag in ['protocol', 'protocol-sha', 'output']:
        execution.add_argument('--'+flag, required=True)
    args = parser.parse_args()
    checked = prepare(args.output) if args.command == 'prepare' else run(args.protocol, args.protocol_sha, args.output)
    print(json.dumps(checked, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
