#!/usr/bin/env python3
"""Certify simultaneous PTEN RNA/protein resource demand on one native GEM."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import libsbml
import numpy as np
from cobra.util.array import create_stoichiometric_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vhcell.biosynthesis import build_protein_task, capacity_endpoints, mass_flux_from_mol_s
from vhcell.joint_resources import prepare_joint_certificate, joint_flux_witness
from vhcell.rna_biosynthesis import build_rna_task

PLAN_SHA = 'e8b978be7e281a0705424633c495dc07a2a596aa55d0c2a2eb311aaf119e1f2d'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_script(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def public(endpoint):
    return {key: value for key, value in endpoint.items() if not key.startswith('_')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if shutil.disk_usage('.').free < 1_100_000_000:
        raise RuntimeError('Preserve the shared free-disk buffer')
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = Path('models/pten_joint_resource_protocol_v1.json')
    if digest(plan_path) != PLAN_SHA:
        raise ValueError('The registered joint-resource plan changed')
    plan = json.loads(plan_path.read_text())
    if len(plan['protein_references']) != 3 or len(plan['rna_references']) != 2:
        raise ValueError('The registered interface requires three protein and two RNA alternatives')
    for key, size in [('protein_mixture_weights', 3), ('RNA_mixture_weights', 2)]:
        weights = np.asarray(plan[key], dtype=float)
        if weights.shape != (size,) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or abs(weights.sum() - 1) > 1e-14:
            raise ValueError('Each independent reference family needs its own normalized mixture')
    if any(digest(path) != sha for path, sha in plan['input_sha256'].items()):
        raise ValueError('A pinned source, sequence or retained trajectory differs')
    baseline = json.loads(Path('runs/pten_coupling_v2/summary.json').read_text())
    references = json.loads(Path('results/pten_transcription_feasibility.json').read_text())
    if (not baseline['passed_chemical_numerical_coupling_checks'] or not references['passed']
            or plan['protein_references'] != baseline['protocol']['isoforms']
            or plan['rna_references'] != list(references['references'].values())
            or plan['schema_reference_trace'] not in plan['input_sha256']
            or any(entry['path'] not in plan['input_sha256'] for entry in plan['traces'])):
        raise ValueError('The reference counts or retained trace registration differ from authenticated inputs')
    code = [Path(__file__), *[Path('src/vhcell') / (name + '.py') for name in
        ['biosynthesis', 'rna_biosynthesis', 'joint_resources', 'metabolism']],
        *[Path('scripts') / (name + '.py') for name in
        ['run_pten_coupling', 'reproduce_metabolism', 'audit_pten_transcription', 'run_python']],
        Path('requirements.lock.txt')]
    code_hashes = {str(path): digest(path) for path in sorted(set(code) | set(Path('src/vhcell').glob('*.py')))}
    (args.output / 'manifest.json').write_text(json.dumps({'plan_sha256': PLAN_SHA,
        'input_sha256': plan['input_sha256'], 'code_sha256': code_hashes}, indent=2) + '\n')
    transcription = load_script('audit_pten_transcription')
    source = transcription.source_context(Path('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'))
    analytic = source['analytic_inputs']
    protein_bound = json.loads(Path('results/pten_continuous_demand_bound.json').read_text())
    if (not protein_bound['passed'] or protein_bound['birth_bound_mol_chain_s'] != plan['protein_bound_mol_s']
            or protein_bound['native_model_sha256'] != digest('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml')):
        raise ValueError('The inherited protein-demand bound differs from the authenticated source')
    # Conservative decimal bounds, chosen before joint LP outputs. They avoid
    # needing equilibrium-roundoff arguments for the very fast promoter clock.
    if not (analytic['total'] < .001 and analytic['transcription'] < .002056
            and analytic['volume'] <= 5.25e-12 and .002056 * .001 * 5.25e-21 < plan['rna_bound_mol_s']):
        raise ValueError('The conservative continuous RNA-birth bound is not established')
    native_doc = libsbml.readSBMLFromFile('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml')
    native_model = native_doc.getModel()
    k = native_model.getParameter('k104_1').getValue()
    half = native_model.getParameter('k104_2').getValue()
    with np.load(plan['schema_reference_trace'], allow_pickle=False) as schema:
        expected_ids = schema['species'].tolist()
    if (len(expected_ids) != 1197 or expected_ids[-1] != 'cumulative_PTEN_birth_cytoplasmic_reference'
            or set(expected_ids[:-1]) != {species.getId() for species in native_model.getListOfSpecies()}):
        raise ValueError('The authenticated baseline schema differs from native species plus one birth counter')
    traces = {}
    for entry in plan['traces']:
        with np.load(entry['path'], allow_pickle=False) as saved:
            values = {key: saved[key].copy() for key in saved.files}
        ids, concentrations, times = values['species'].tolist(), values['concentrations'], values['times']
        if (ids != expected_ids or not np.array_equal(times, np.linspace(0, 86400, 241))
                or concentrations.shape != (241, 1197)):
            raise ValueError('The retained source trajectory has a different grid/state schema')
        if (values['birth_rate_mol_s'].shape != (241,) or values['cumulative_birth_mol'].shape != (241,)
                or not np.all(np.isfinite(values['birth_rate_mol_s']))
                or not np.all(np.isfinite(values['cumulative_birth_mol']))
                or values['cumulative_birth_mol'][0] != 0 or np.any(np.diff(values['cumulative_birth_mol']) < -1e-28)):
            raise ValueError('Finite monotone gross-birth amounts on the same grid are required')
        if entry['birth_mode'] == 'off' and (np.any(values['birth_rate_mol_s'] != 0)
                                           or np.any(values['cumulative_birth_mol'] != 0)):
            raise ValueError('Protein-birth-off must have literal zero protein resources')
        inputs = {**analytic, 'transcription': 0 if entry['transcription_off'] else analytic['transcription']}
        rna = transcription.rna_trajectory(times, **inputs)
        observed_rna = concentrations[:, ids.index('m_PTEN')]
        if np.any(observed_rna < 0) or not np.allclose(values['cumulative_birth_mol'],
                concentrations[:, -1] * analytic['volume'] * 1e-9, rtol=1e-12, atol=1e-40):
            raise ValueError('Physical mRNA or amount-counter/state-coordinate consistency failed')
        rna_error = float(np.max(abs(observed_rna - rna['rna_nM']) / (1e-12 + 1e-6 * abs(rna['rna_nM']))))
        if rna_error > 1:
            raise ValueError('A retained RNA trace differs from its closed analytic source')
        factor = concentrations[:, ids.index('EIF4E')]
        gate = factor / (half + factor)
        if entry['birth_mode'] == 'fixed_initial_gate':
            gate = np.full_like(gate, gate[0])
        elif entry['birth_mode'] == 'off':
            gate = np.zeros_like(gate)
        elif entry['birth_mode'] != 'native':
            raise ValueError('Unreviewed protein-birth mechanism')
        expected = k * observed_rna * gate * analytic['volume'] * 1e-9
        if (not np.all(np.isfinite(concentrations)) or np.any(factor < 0)
                or np.any(values['birth_rate_mol_s'] < 0)
                or not np.allclose(expected, values['birth_rate_mol_s'], rtol=1e-12, atol=1e-40)
                or np.max(values['birth_rate_mol_s']) > plan['protein_bound_mol_s'] * (1+1e-12)
                or np.max(rna['gross_rna_birth_rate_mol_s']) > plan['rna_bound_mol_s']):
            raise ValueError('A retained event rate differs or exceeds its physical-domain bound')
        protein_amount, rna_amount = float(values['cumulative_birth_mol'][-1]), float(rna['gross_rna_birth_mol'][-1])
        traces[entry['name']] = {'protein_rates': values['birth_rate_mol_s'],
            'rna_rates': rna['gross_rna_birth_rate_mol_s'],
            'protein_birth_mol': protein_amount, 'rna_birth_mol': rna_amount,
            'protein_cost_alternatives': {ref['reference_id']: {
                'AA_incorporation_mol': {aa: count * protein_amount for aa, count in ref['amino_acid_counts'].items()},
                'charging_ATP_to_AMP_mol': ref['length'] * protein_amount,
                'elongation_GTP_to_GDP_mol': 2 * (ref['length']-1) * protein_amount} for ref in plan['protein_references']},
            'RNA_cost_alternatives': {ref['identifier']: {
                'NTP_incorporation_mol': transcription.nucleotide_demand(ref['base_counts'], rna_amount),
                'polymerization_PPi_mol': (ref['length']-1) * rna_amount} for ref in plan['rna_references']},
            'RNA_analytic_maximum_normalized_error': rna_error}
    models, medium = load_script('run_pten_coupling').load_models()
    results = {}
    for context, native in models.items():
        print('Building common protein/RNA operator:', context, flush=True)
        union, audits = native, []
        for index, reference in enumerate(plan['protein_references']):
            union, audit = build_protein_task(union, reference['amino_acid_counts'], label='JointPTEN_P' + str(index))
            audits.append({'kind': 'protein', 'reference': reference['reference_id'], **audit})
        for index, reference in enumerate(plan['rna_references']):
            union, audit = build_rna_task(union, reference['base_counts'], label='JointPTEN_R' + str(index), compartment='n')
            # The existing LP helper's historical key names a task column; this
            # adapter does not relabel an RNA event as a protein translation.
            audits.append({'kind': 'RNA', 'reference': reference['identifier'],
                           'translation_reaction': audit['polymerization_reaction'], **audit})
        endpoints = []
        for index, audit in enumerate(audits):
            print('Solving pure endpoint:', context, audit['kind'], audit['reference'], flush=True)
            with union:
                for other, other_audit in enumerate(audits):
                    if other != index:
                        for key in ['translation_reaction', 'delivery_reaction']:
                            union.reactions.get_by_id(other_audit[key]).bounds = (0, 0)
                endpoint = capacity_endpoints(union, audit)
            if endpoint['capacity'] is None or endpoint['capacity'] <= 0:
                raise ValueError('Joint source lacks a resolved positive pure endpoint: ' + str(public(endpoint)))
            endpoints.append(endpoint)
            np.savez_compressed(args.output / (context + '_endpoint_' + str(index) + '.npz'),
                ids=np.asarray(endpoint['_reaction_ids']), zero=endpoint['_zero_fluxes'], peak=endpoint['_capacity_fluxes'])
        matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr()
        bounds = np.asarray([reaction.bounds for reaction in union.reactions])
        certificate = prepare_joint_certificate(endpoints, matrix, bounds)
        capacities = np.asarray([endpoint['capacity'] for endpoint in endpoints])
        worst_mass = min(plan['dry_mass_scaling_pg'])
        protein_q = mass_flux_from_mol_s(plan['protein_bound_mol_s'], dry_mass_pg=worst_mass)
        rna_q = mass_flux_from_mol_s(plan['rna_bound_mol_s'], dry_mass_pg=worst_mass)
        # Each reference family has its OWN simplex: one protein event stream
        # and one RNA event stream, not five full copies of their demands.
        worst_load = protein_q / min(capacities[:3]) + rna_q / min(capacities[3:])
        if worst_load > 1:
            raise ValueError('The continuous joint demand lacks a universal reference-mixture certificate')
        corner_certificates = []
        for protein_index in range(3):
            for rna_index in range(3, 5):
                requested = np.zeros(5)
                requested[protein_index], requested[rna_index] = protein_q, rna_q
                witness = joint_flux_witness(certificate, requested, include_fluxes=False)
                if not witness['admitted']:
                    raise ValueError('A continuous-bound pure reference pair failed its joint witness')
                corner_certificates.append({'protein_reference': audits[protein_index]['reference'],
                    'RNA_reference': audits[rna_index]['reference'], **witness})
        checks = []
        for name, trace in traces.items():
            for mass in plan['dry_mass_scaling_pg']:
                maximum_weight = maximum_residual = maximum_increment = 0.
                for protein_rate, rna_rate in zip(trace['protein_rates'], trace['rna_rates']):
                    requested = np.r_[np.asarray(plan['protein_mixture_weights']) * mass_flux_from_mol_s(float(protein_rate), dry_mass_pg=mass),
                                      np.asarray(plan['RNA_mixture_weights']) * mass_flux_from_mol_s(float(rna_rate), dry_mass_pg=mass)]
                    witness = joint_flux_witness(certificate, requested, include_fluxes=False)
                    if not witness['admitted']:
                        raise ValueError('A simultaneous retained RNA/protein request failed its resource witness')
                    maximum_weight = max(maximum_weight, witness['sum_endpoint_weights'])
                    maximum_residual = max(maximum_residual, witness['maximum_balance_residual'])
                    maximum_increment = max(maximum_increment, max(witness['incremental_balance_per_event']))
                checks.append({'condition': name, 'dry_mass_pg': mass, 'requests_checked': len(trace['protein_rates']),
                    'all_admitted': True, 'maximum_weight_sum': maximum_weight,
                    'maximum_balance_residual': maximum_residual, 'maximum_incremental_balance_per_event': maximum_increment})
        results[context] = {'tasks': [{'audit': audit, 'endpoint': public(endpoint)} for audit, endpoint in zip(audits, endpoints)],
            'continuous_all_reference_mixtures': {'maximum_weight_sum': worst_load, 'dry_mass_pg': worst_mass,
                'protein_bound_request': protein_q, 'RNA_bound_request': rna_q,
                'proof': 'Independent simplexes: sup(sum protein q_i/c_i + sum RNA q_j/c_j)=q_protein/min(c_protein)+q_RNA/min(c_RNA).',
                'corner_witnesses': corner_certificates}, 'retained_trace_checks': checks}
    if (digest(plan_path) != PLAN_SHA or any(digest(path) != sha for path, sha in plan['input_sha256'].items())
            or any(digest(path) != sha for path, sha in code_hashes.items())):
        raise ValueError('A registered source, input or implementation changed during execution')
    if sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file()) > 20 * 1024**2:
        raise RuntimeError('Joint-resource output exceeds its20MiB retained budget')
    summary = {'protocol': plan, 'metabolism': results, 'expression_events': {name: {key: value for key, value in trace.items()
        if key not in {'protein_rates', 'rna_rates'}} for name, trace in traces.items()},
        'Human2_QC_medium': medium, 'source_files_unchanged': True,
        'passed_joint_chemical_numerical_checks': True, 'independent_experimental_validation': False,
        'wall_seconds': time.monotonic() - started}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'wall_seconds': summary['wall_seconds'], 'continuous_worst_load': {
        name: result['continuous_all_reference_mixtures']['maximum_weight_sum'] for name, result in results.items()}}, indent=2))


if __name__ == '__main__':
    main()
