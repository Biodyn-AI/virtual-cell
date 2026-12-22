#!/usr/bin/env python3
"""Execute the frozen first PTEN birth/resource coupling on the remote host."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import cobra
import numpy as np
import scipy.io
from cobra.util.array import create_stoichiometric_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vhcell.biosynthesis import AA_BINDINGS, build_protein_task, capacity_endpoints, flux_witness, mass_flux_from_mol_s
from vhcell.expression_amounts import AVOGADRO_SI
from vhcell.metabolism import close_uptakes, cap_uptake, matching_exchanges
from vhcell.signaling import LIGANDS
from vhcell.signaling_demand import simulate_birth_amounts

PLAN_SHA256 = '039236ab64630faa12f038f233102ea1ac2196631defbf60bfaf843c5a72d368'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def summary_endpoint(endpoint):
    return {key: value for key, value in endpoint.items() if not key.startswith('_')}


def load_models():
    # Reuse the exact independently reproduced Human2 QC medium implementation.
    module_path = Path(__file__).with_name('reproduce_metabolism.py')
    spec = importlib.util.spec_from_file_location('native_metabolic_protocol', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    human2 = cobra.io.read_sbml_model('artifacts/metabolism/human2.xml')
    medium = module.apply_hams_regression_medium(human2, Path('artifacts/metabolism/human2_tasks.txt'))
    if medium['unresolved']:
        raise ValueError('The pinned Human2 QC medium has unresolved inputs')
    data = scipy.io.loadmat('artifacts/metabolism/mcf10a_regp20.mat', variable_names=['GP_model_20perc_bounds'])
    regp = cobra.io.mat.from_mat_struct(data['GP_model_20perc_bounds'], model_id='GP_model_20perc_bounds')
    return {'Human2_Ham_QC': human2, 'MCF10A_REGP': regp}, medium


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if shutil.disk_usage(root).free < 1_100_000_000:
        raise RuntimeError('Preserve the shared free-disk buffer')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    plan_path = Path('models/pten_coupling_protocol_v3.json')
    if digest(plan_path) != PLAN_SHA256:
        raise ValueError('Coupling plan changed; preserve this experiment registration')
    plan = json.loads(plan_path.read_text())
    inputs = {'native_sbml': Path('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'),
              'human2': Path('artifacts/metabolism/human2.xml'),
              'regp': Path('artifacts/metabolism/mcf10a_regp20.mat'),
              'human2_medium': Path('artifacts/metabolism/human2_tasks.txt'),
              'continuous_bound': Path('results/pten_continuous_demand_bound.json'),
              'isoform_report': Path('results/pten_isoforms.json')}
    before = {name: digest(path) for name, path in inputs.items()}
    for name in inputs:
        if before[name] != plan[name + '_sha256']:
            raise ValueError('Pinned coupling input differs: ' + name)
    source_files = [Path(__file__).resolve(), root/'src/vhcell/biosynthesis.py', root/'src/vhcell/signaling_demand.py',
                    root/'src/vhcell/expression_amounts.py', root/'src/vhcell/signaling_sparse.py',
                    root/'src/vhcell/metabolism.py', root/'src/vhcell/signaling.py',
                    root/'scripts/reproduce_metabolism.py', root/'scripts/run_python.py', root/'requirements.lock.txt']
    frozen = {'plan_sha256': PLAN_SHA256, 'inputs_sha256': before,
              'code_sha256': {str(path.relative_to(root)): digest(path) for path in source_files}}
    (args.output/'manifest.json').write_text(json.dumps(frozen, indent=2)+'\n')
    bound = json.loads(inputs['continuous_bound'].read_text())
    if not bound['passed'] or bound['native_model_sha256'] != before['native_sbml']:
        raise ValueError('Continuous demand bound does not belong to this source model')
    continuous_bound = float(bound['birth_bound_mol_chain_s'])
    if not np.isfinite(continuous_bound) or continuous_bound <= 0:
        raise ValueError('A positive finite source-proven birth bound is required')
    results, traces = {}, {}
    sbml = inputs['native_sbml'].read_text()
    times = np.linspace(0, plan['duration_seconds'], plan['recorded_times'])
    for condition in plan['conditions']:
        name = condition['name']
        print('Integrating expression amount boundary:', name, flush=True)
        trajectory = simulate_birth_amounts(sbml, {key: condition['egf_nM'] if key == 'E' else 0 for key in LIGANDS},
            times, birth_mode=condition['birth_mode'], rtol=condition['rtol'])
        np.savez_compressed(args.output/(name+'.npz'), times=times, species=np.asarray(trajectory['species']),
            concentrations=trajectory['native_concentrations'], cumulative_birth_mol=trajectory['cumulative_birth_mol'],
            birth_rate_mol_s=trajectory['birth_rate_mol_s'])
        traces[name] = trajectory
        if (np.max(trajectory['birth_rate_mol_s']) > continuous_bound*(1+1e-12)
                or np.max(trajectory['cumulative_birth_mol']-continuous_bound*times) > 1e-26):
            raise ValueError('Sampled production/integral violates the independently proved bound')
        concentrations = trajectory['native_concentrations']
        summary = {'birth_mode': condition['birth_mode'], 'initial_birth_mol_s': float(trajectory['birth_rate_mol_s'][0]),
            'minimum_birth_mol_s': float(np.min(trajectory['birth_rate_mol_s'])),
            'maximum_birth_mol_s': float(np.max(trajectory['birth_rate_mol_s'])),
            'integrated_birth_mol': float(trajectory['cumulative_birth_mol'][-1]),
            'integrated_SI_event_equivalents': float(trajectory['cumulative_birth_mol'][-1]*AVOGADRO_SI),
            'minimum_native_concentration': float(np.min(concentrations[:, :-1])),
            'selected_traces_nM': {key: concentrations[:, trajectory['species'].index(key)].tolist()
                                   for key in ['EIF4E', 'm_PTEN', 'PTEN']},
            'nfev': trajectory['nfev'], 'njev': trajectory['njev']}
        if condition['birth_mode'] == 'off' and (summary['integrated_birth_mol'] != 0 or np.any(trajectory['birth_rate_mol_s'])):
            raise ValueError('Birth-off control consumed resources')
        results[name] = summary
    primary, tight = [traces[key] for key in ['EGF_1nM', 'EGF_1nM_tight']]
    state_error = np.abs(primary['native_concentrations'][:, :-1] - tight['native_concentrations'][:, :-1])
    scale = 1e-6 + 0.005*np.maximum(abs(primary['native_concentrations'][:, :-1]), abs(tight['native_concentrations'][:, :-1]))
    amount_error = abs(primary['cumulative_birth_mol'] - tight['cumulative_birth_mol'])
    amount_scale = 1e-26 + 1e-5*np.maximum(abs(primary['cumulative_birth_mol']), abs(tight['cumulative_birth_mol']))
    numerical = {'all_state_maximum_normalized_error': float(np.max(state_error/scale)),
                 'cumulative_amount_maximum_normalized_error': float(np.max(amount_error/amount_scale))}
    if max(numerical.values()) > 1:
        raise ValueError('Frozen amount/state convergence criterion failed')
    print('Evaluating metabolic resource tasks and mixture certificates', flush=True)
    models, medium = load_models()
    metabolic = {}
    worst_rate = continuous_bound
    worst_request = mass_flux_from_mol_s(worst_rate, dry_mass_pg=min(plan['dry_mass_scaling_pg']))
    for name, native in models.items():
        union, audits = native, []
        for index, isoform in enumerate(plan['isoforms']):
            union, audit = build_protein_task(union, isoform['amino_acid_counts'], label='PTEN_' + str(index))
            audits.append(audit)
        endpoints = []
        for index, audit in enumerate(audits):
            with union:
                for other, other_audit in enumerate(audits):
                    if other != index:
                        for key in ['translation_reaction', 'delivery_reaction']:
                            union.reactions.get_by_id(other_audit[key]).bounds = (0, 0)
                endpoint = capacity_endpoints(union, audit)
            if endpoint['capacity'] is None or endpoint['capacity'] <= 0:
                raise ValueError(f'{name} has no resolved positive production endpoint: {summary_endpoint(endpoint)}')
            # Every pure endpoint must have all other isoform events exactly0.
            for other, other_audit in enumerate(audits):
                for key in ['translation_reaction', 'delivery_reaction']:
                    column = endpoint['_reaction_ids'].index(other_audit[key])
                    if endpoint['_zero_fluxes'][column] != 0 or (other != index and endpoint['_capacity_fluxes'][column] != 0):
                        raise ValueError('Pure isoform endpoint contains another birth event')
            endpoints.append(endpoint)
            np.savez_compressed(args.output/(name+'_endpoint_'+str(index)+'.npz'),
                ids=np.asarray(endpoint['_reaction_ids']), zero=endpoint['_zero_fluxes'], peak=endpoint['_capacity_fluxes'])
        per_isoform = []
        for isoform, audit, endpoint in zip(plan['isoforms'], audits, endpoints):
            checks = []
            for condition_name, trace in traces.items():
                for mass in plan['dry_mass_scaling_pg']:
                    witnesses = [flux_witness(endpoint, mass_flux_from_mol_s(float(rate), dry_mass_pg=mass), include_fluxes=False)
                                 for rate in trace['birth_rate_mol_s']]
                    if not all(w['admitted'] for w in witnesses):
                        raise ValueError('An actual expression request failed its resource certificate')
                    checks.append({'condition': condition_name, 'dry_mass_pg': mass,
                        'all_requests_admitted': True, 'maximum_capacity_fraction': max(w['capacity_fraction'] for w in witnesses),
                        'maximum_balance_residual': max(w['maximum_balance_residual'] for w in witnesses),
                        'maximum_incremental_balance_per_chain': max(w['incremental_balance_per_chain'] for w in witnesses)})
            above = flux_witness(endpoint, 1.01*endpoint['capacity'], include_fluxes=False)
            if above['admitted']:
                raise ValueError('Above-capacity request was admitted')
            bound_certificate = flux_witness(endpoint,worst_request,include_fluxes=False)
            if not bound_certificate['admitted']:
                raise ValueError('The continuous physical-domain demand bound lacks a resource witness')
            per_isoform.append({'reference': isoform['reference_id'], 'task': audit,
                'endpoint': summary_endpoint(endpoint), 'request_checks': checks,
                'continuous_bound_request_certificate': bound_certificate,
                'minimum_dry_mass_pg_for_analytic_bound': continuous_bound*3.6e18/endpoint['capacity'],
                'above_capacity_rejected': above,
                'gross_ORF_AA_incorporations_per_birth_event': isoform['amino_acid_counts']})
        # All pure endpoints are embedded in this SAME operator. Common bounds
        # have all three nonnegative tasks open; no temporary zero constraint remains.
        weights = np.asarray(plan['mixture_sensitivity_weights'])
        theta = weights*worst_request/np.asarray([e['capacity'] for e in endpoints])
        common_zero = endpoints[0]['_zero_fluxes']
        mixture = (1-float(theta.sum()))*common_zero + sum(t*e['_capacity_fluxes'] for t,e in zip(theta,endpoints))
        matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr()
        bounds = np.asarray([r.bounds for r in union.reactions])
        residual = float(np.max(abs(matrix@mixture)))
        scaled_residual = float(np.max(abs(matrix@mixture)/np.maximum(1,np.asarray(abs(matrix)@abs(mixture)).ravel())))
        increment = sum(t*(e['_capacity_fluxes']-common_zero) for t,e in zip(theta,endpoints))
        incremental_error = float(np.max(abs(matrix@increment))/worst_request) if worst_request else 0.0
        bound_error = float(max(0,np.max(bounds[:,0]-mixture),np.max(mixture-bounds[:,1])))
        if (not np.all(np.isfinite(mixture)) or not np.isfinite(incremental_error)
                or theta.sum() > 1 or residual > 1e-9 or scaled_residual > 1e-9
                or bound_error > 1e-9 or incremental_error > 1e-6):
            raise ValueError('Common-operator isoform-mixture witness failed')
        for weight,audit in zip(weights,audits):
            for key in ['translation_reaction','delivery_reaction']:
                observed = mixture[endpoints[0]['_reaction_ids'].index(audit[key])]
                if abs(observed-weight*worst_request) > 1e-10*worst_request:
                    raise ValueError('Mixture duplicated or lost a protein birth event')
        metabolic[name] = {'isoforms': per_isoform, 'mixture': {'weights': weights.tolist(),
            'worst_declared_request':worst_request,'sum_endpoint_weights':float(theta.sum()),
            'maximum_balance_residual':residual,'maximum_bound_violation':bound_error,
            'maximum_row_scaled_residual':scaled_residual,'incremental_balance_per_chain':incremental_error,
            'sufficient_mixture_capacity':float(1/np.sum(weights/np.asarray([e['capacity'] for e in endpoints]))),
            'interpretation':'Feasibility witness, not optimal mixed-isoform allocation or inferred cell mixture.'}}
    # Diagnostic source interventions are kept distinct from the native REGP
    # measured-exchange context, where uptake removal may invalidate the baseline.
    controls = {}
    for control in ['closed_uptakes','closed_lysine']:
        source = models['Human2_Ham_QC'].copy()
        if control == 'closed_uptakes':
            close_uptakes(source)
        else:
            found = matching_exchanges(source, ('lysine',))
            if not found:
                raise ValueError('No exact lysine exchange for the declared control')
            for reaction in found:
                cap_uptake(reaction, 0)
        task,audit = build_protein_task(source, plan['isoforms'][0]['amino_acid_counts'], label='PTEN_control')
        endpoint = capacity_endpoints(task,audit)
        controls[control] = summary_endpoint(endpoint)
        controls[control]['positive_native_request'] = flux_witness(endpoint, worst_request, include_fluxes=False)
    after = {name:digest(path) for name,path in inputs.items()}
    if before != after or any(digest(root/path)!=sha for path,sha in frozen['code_sha256'].items()):
        raise ValueError('Source or implementation changed during the experiment')
    output_bytes = sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())
    if output_bytes > 50*1024**2:
        raise RuntimeError('Coupling output exceeds its50MiB retained budget')
    summary = {'created_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':PLAN_SHA256,
        'scope':plan['scope'],'protocol':plan,'expression':results,'numerical_controls':numerical,
        'continuous_physical_domain_birth_bound_mol_s':continuous_bound,
        'metabolism':metabolic,'source_intervention_diagnostics':controls,'Human2_QC_medium':medium,
        'source_files_unchanged':True,'wall_seconds':time.monotonic()-started,'artifact_bytes_before_summary':output_bytes,
        'environment':{key:importlib.metadata.version(key) for key in ['numpy','scipy','cobra','python-libsbml','libroadrunner','swiglpk']},
        'passed_chemical_numerical_coupling_checks':True,'independent_experimental_validation':False,
        'limitations':['Biomass0 conditional supply tasks are not a matched growingMCF10A physiological fit.',
            'No fitted metabolic feedback or arbitrary flux multiplier is enabled.',
            'Sequence branches bound declared ORF incorporation costs; actual cell isoform fractions remain unknown.',
            'The metabolic witness is nonunique; its flux allocation is not a point prediction.',
            'Charging/elongation lower bound omits additional expression and processing costs.']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'output':str(args.output),'wall_seconds':summary['wall_seconds'],
                      'expression_event_equivalents':{key:value['integrated_SI_event_equivalents'] for key,value in results.items()}},indent=2))


if __name__ == '__main__':
    main()
