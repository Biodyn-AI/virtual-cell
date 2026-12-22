#!/usr/bin/env python3
"""Registered PTEN-specific transcription-off source/model control, not a drug."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time

import libsbml
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.signaling import LIGANDS
from vhcell.signaling_demand import simulate_birth_amounts
from vhcell.signaling_sparse import ConcentrationRHS

PLAN_SHA256 = '3bc3e8c9d9ea235d015a832650358a5ed68a8532978520ecf000c850a622ab81'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def symbols(node):
    if node is None:
        return set()
    found = {node.getName()} if node.isName() else set()
    for index in range(node.getNumChildren()):
        found.update(symbols(node.getChild(index)))
    return found


def transcription_off_candidate(source):
    """Change only the unique constant; restoration must recover all structure."""
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    if (model is None or any(document.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
                             for i in range(document.getNumErrors()))):
        raise ValueError('Unreadable source SBML')
    if model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments() or model.getNumFunctionDefinitions():
        raise ValueError('Hidden parameter dependencies or state writes are unsupported')
    parameter = model.getParameter('k2822_1')
    if parameter is None or not parameter.getConstant() or not np.isfinite(parameter.getValue()) or parameter.getValue() <= 0:
        raise ValueError('Positive constant PTEN transcription coefficient required')
    for item in model.getListOfReactions():
        law = item.getKineticLaw()
        if law is None:
            raise ValueError('Every source reaction needs a kinetic law')
        local_parameters = list(law.getListOfLocalParameters()) + list(law.getListOfParameters())
        if any(local.getId() == 'k2822_1' for local in local_parameters):
            raise ValueError('A reaction-local parameter cannot shadow the global transcription switch')
    usage = [reaction.getId() for reaction in model.getListOfReactions()
             if 'k2822_1' in symbols(reaction.getKineticLaw().getMath())]
    if usage != ['vTC102']:
        raise ValueError('PTEN transcription parameter must have one exact owner')
    reaction = model.getReaction('vTC102')
    formula = '(k2822_1 * ag_PTEN + k2822_2 * ag_PTEN * 0) * Cytoplasm'
    if (libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) != formula
            or reaction.getNumReactants() or reaction.getNumProducts() != 1
            or reaction.getProduct(0).getSpecies() != 'm_PTEN' or reaction.getProduct(0).getStoichiometry() != 1):
        raise ValueError('The reviewed sole RNA-production event has changed')
    original_value = parameter.getValue()
    normalized_source = libsbml.writeSBMLToString(document)
    parameter.setValue(0)
    candidate = libsbml.writeSBMLToString(document)
    # Compare complete documents after restoring the sole intended change, not
    # just selected species or kinetic laws. The native input string/file is read-only.
    restored = libsbml.readSBMLFromString(candidate)
    restored.getModel().getParameter('k2822_1').setValue(original_value)
    if libsbml.writeSBMLToString(restored) != normalized_source:
        raise ValueError('Unintended candidate structure change')
    return candidate, {'parameter': 'k2822_1', 'parameter_usage': usage,
                       'old_value': original_value, 'new_value': 0.,
                       'all_other_structure_preserved': True, 'initial_RNA_preserved': True,
                       'model_id_preserved': model.getId(), 'candidate_sha256': hashlib.sha256(candidate.encode()).hexdigest()}


def analytic_bounds(times, *, rna0_nM, rna_decay, translation, volume):
    times = np.asarray(times, float)
    values = [rna0_nM, rna_decay, translation, volume]
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0 or not np.all(np.isfinite(times))
            or not np.all(np.diff(times) > 0) or not np.all(np.isfinite(values)) or min(values) <= 0):
        raise ValueError('Positive finite source constants and increasing zero-origin time grid required')
    remaining = np.exp(-rna_decay*times)
    maximum_initial = translation*rna0_nM*volume*1e-9
    return {'rna_nM': rna0_nM*remaining, 'birth_ceiling_mol_s': maximum_initial*remaining,
            'cumulative_birth_ceiling_mol': maximum_initial*(-np.expm1(-rna_decay*times))/rna_decay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    plan_path = root/'models/pten_transcription_off_protocol_v2.json'
    if digest(plan_path) != PLAN_SHA256:
        raise ValueError('The registered protocol changed')
    plan = json.loads(plan_path.read_text())
    free = shutil.disk_usage(root).free
    project_bytes = sum(path.stat().st_size for path in root.rglob('*') if path.is_file())
    if free-plan['maximum_output_bytes'] < 1024**3 or project_bytes+plan['maximum_output_bytes'] >= 1024**3:
        raise RuntimeError('Preserve project and free-disk budgets')
    frozen = {}
    for relative, expected in plan['input_and_module_sha256'].items():
        if digest(root/relative) != expected:
            raise ValueError('A pinned source/reference/module changed: '+relative)
        frozen[relative] = expected
    frozen[str(Path(__file__).resolve().relative_to(root))] = digest(__file__)
    frozen[str(plan_path.relative_to(root))] = PLAN_SHA256
    native_path = root/plan['native_sbml_path']
    candidate, proof = transcription_off_candidate(native_path.read_text())
    if proof['candidate_sha256'] != plan['candidate_sha256']:
        raise ValueError('Candidate construction differs from the registration')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    candidate_path = args.output/'SPARCED_PTEN_transcription_off.xml'
    with candidate_path.open('x') as handle:
        handle.write(candidate)
    frozen_candidate = digest(candidate_path)
    (args.output/'manifest.json').write_text(json.dumps({'plan_sha256': PLAN_SHA256,
        'frozen_source_and_code_sha256': frozen, 'candidate': proof,
        'resources_before': {'project_bytes': project_bytes, 'free_disk_bytes': free}}, indent=2)+'\n')
    document = libsbml.readSBMLFromString(candidate)
    model = document.getModel()
    constants = {'rna0_nM': model.getSpecies('m_PTEN').getInitialConcentration(),
                 'rna_decay': model.getParameter('k2963').getValue(),
                 'translation': model.getParameter('k104_1').getValue(),
                 'volume': model.getCompartment('Cytoplasm').getSize()}
    times = np.linspace(0, plan['duration_seconds'], plan['recorded_times'])
    bounds = analytic_bounds(times, **constants)
    ligands = {key: plan['EGF_nM'] if key == 'E' else 0 for key in LIGANDS}
    audit_rhs = ConcentrationRHS(candidate, ligands)
    tc_index = list(audit_rhs.roadrunner.model.getReactionIds()).index('vTC102')
    traces, checks = {}, {}
    for condition in plan['conditions']:
        name = condition['name']
        print('Integrating registered PTEN transcription-off:', name, flush=True)
        trace = simulate_birth_amounts(candidate, ligands, times, birth_mode='native', rtol=condition['rtol'])
        if tuple(trace['species'][:-1]) != audit_rhs.species:
            raise ValueError('Trajectory and reaction-audit state orders differ')
        rna = trace['native_concentrations'][:, trace['species'].index('m_PTEN')]
        if np.any(trace['native_concentrations'][:, trace['species'].index('EIF4E')] < 0):
            raise ValueError('The physical-domain birth bound requires nonnegative EIF4E')
        source_rna_rates = []
        for index, t in enumerate(times):
            audit_rhs(t, trace['native_concentrations'][index, :-1])
            source_rna_rates.append(float(audit_rhs.roadrunner.model.getReactionRates()[tc_index])*1e-9)
        source_rna_rates = np.asarray(source_rna_rates)
        if np.any(source_rna_rates != 0):
            raise ValueError('Transcription-off has a nonzero source RNA-birth rate')
        # Structural zero law gives an identically zero RNA counter; this is not
        # a new ODE coordinate or a claim that existing RNA has disappeared.
        rna_counter = np.zeros_like(times)
        rna_error = float(np.max(abs(rna-bounds['rna_nM'])/(1e-12+1e-6*bounds['rna_nM'])))
        rate_violation = float(np.max(np.maximum(0, trace['birth_rate_mol_s']-bounds['birth_ceiling_mol_s'])/
                                      (1e-30+1e-6*bounds['birth_ceiling_mol_s'])))
        integral_violation = float(np.max(np.maximum(0, trace['cumulative_birth_mol']-bounds['cumulative_birth_ceiling_mol'])/
                                          (1e-26+1e-6*bounds['cumulative_birth_ceiling_mol'])))
        if (rna_error > 1 or rate_violation > 1 or integral_violation > 1
                or trace['birth_rate_mol_s'][0] <= 0 or trace['cumulative_birth_mol'][-1] <= 0):
            raise ValueError('Frozen RNA decay/protein continuation/analytic bound criterion failed')
        np.savez_compressed(args.output/(name+'.npz'), times=times, species=np.asarray(trace['species']),
            concentrations=trace['native_concentrations'], cumulative_birth_mol=trace['cumulative_birth_mol'],
            birth_rate_mol_s=trace['birth_rate_mol_s'], cumulative_RNA_birth_mol=rna_counter,
            RNA_birth_rate_mol_s=source_rna_rates)
        checks[name] = {'maximum_normalized_RNA_exponential_error': rna_error,
            'maximum_normalized_protein_birth_ceiling_violation': rate_violation,
            'maximum_normalized_cumulative_birth_bound_violation': integral_violation,
            'gross_RNA_birth_mol': 0., 'RNA_counter_basis': 'Identically zero by source law; source rate replay exactly0 at every recorded state.',
            'gross_protein_birth_mol': float(trace['cumulative_birth_mol'][-1]),
            'initial_protein_birth_mol_s': float(trace['birth_rate_mol_s'][0]),
            'final_protein_birth_mol_s': float(trace['birth_rate_mol_s'][-1]),
            'minimum_protein_birth_mol_s': float(np.min(trace['birth_rate_mol_s'])),
            'final_RNA_fraction': float(rna[-1]/rna[0]),
            'minimum_native_concentration_nM': float(np.min(trace['native_concentrations'][:, :-1])),
            'nfev': trace['nfev'], 'njev': trace['njev'], 'nlu': trace['nlu']}
        traces[name] = trace
        print('Saved:', name, flush=True)
    primary, tight = [traces[condition['name']] for condition in plan['conditions']]
    if primary['species'] != tight['species'] or not np.array_equal(primary['times'], tight['times']):
        raise ValueError('Convergence state orders/time grids differ')
    left, right = primary['native_concentrations'][:, :-1], tight['native_concentrations'][:, :-1]
    state_error = float(np.max(abs(left-right)/(1e-6+.005*np.maximum(abs(left), abs(right)))))
    left, right = primary['cumulative_birth_mol'], tight['cumulative_birth_mol']
    counter_error = float(np.max(abs(left-right)/(1e-26+1e-5*np.maximum(abs(left), abs(right)))))
    if max(state_error, counter_error) > 1:
        raise ValueError('Registered full-state/counter convergence criterion failed')
    if (any(digest(root/path) != sha for path, sha in frozen.items())
            or digest(candidate_path) != frozen_candidate):
        raise ValueError('Native/reference/code/candidate changed during the run')
    sizes = sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())
    project_after = sum(path.stat().st_size for path in root.rglob('*') if path.is_file())
    if (sizes > plan['maximum_output_bytes']-32768 or shutil.disk_usage(root).free <= 1024**3
            or project_after+32768 >= plan['maximum_project_bytes']):
        raise RuntimeError('Output/project/free-disk budget failed')
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'plan_sha256': PLAN_SHA256,
        'scope': plan['scope'], 'protocol': plan, 'source_candidate_proof': proof,
        'source_and_code_sha256': frozen, 'source_candidate_and_code_unchanged': True,
        'conditions': checks, 'numerical_convergence': {'all_state_maximum_normalized_error': state_error,
            'cumulative_protein_birth_maximum_normalized_error': counter_error},
        'analytic_constants': constants, 'analytic_protein_birth_integral_ceiling_mol': float(bounds['cumulative_birth_ceiling_mol'][-1]),
        'physical_domain_qualification': 'Nonnegative mRNA and EIF4E;0<=EIF4E/(k104_2+EIF4E)<=1. Rate need not decline monotonically as the gate moves.',
        'gross_RNA_birth_is_identically_zero': True, 'initial_RNA_removed': False,
        'RNA_reference_report_sha256': plan['input_and_module_sha256']['results/pten_transcription_feasibility.json'],
        'wall_seconds': time.monotonic()-start, 'output_bytes_before_summary': sizes,
        'project_bytes_before_summary': project_after, 'CPU_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'environment': {package: importlib.metadata.version(package) for package in ['numpy','scipy','python-libsbml','libroadrunner']},
        'passed': True, 'experimental_validation': False, 'drug_dose_equivalence': False}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': True, 'output': str(args.output), 'wall_seconds': summary['wall_seconds'],
                      'conditions': checks, 'convergence': summary['numerical_convergence']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
