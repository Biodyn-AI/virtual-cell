#!/usr/bin/env python3
"""Register and admit four independently owned PTEN/DUSP6 resource requests.

This downstream accounting stage never integrates or writes expression states.
A successful pinned expression run is a prerequisite, not a fallback input.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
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
sys.path.insert(0, str(ROOT/'src'))
from vhcell.biosynthesis import mass_flux_from_mol_s

EVENTS = [
    {'name': 'PTEN_RNA', 'reaction': 'vTC102', 'product': 'm_PTEN'},
    {'name': 'PTEN_protein', 'reaction': 'vTL102', 'product': 'PTEN'},
    {'name': 'DUSP6_RNA', 'reaction': 'vTC92', 'product': 'm_DUSP6'},
    {'name': 'DUSP6_protein', 'reaction': 'vTL92', 'product': 'MKP3'},
]
CONDITIONS = ('no_EGF', 'EGF_1nM', 'EGF_1nM_tight', 'EGF_1nM_DUSP6_induced_off')
REFERENCE_PATHS = ['results/pten_isoforms.json', 'results/pten_transcription_feasibility.json',
    'results/pten_sequence_compatibility_v2.json', 'results/dusp6_reference_encoding.json']
METABOLIC_PATHS = ['artifacts/metabolism/human2.xml', 'artifacts/metabolism/human2_tasks.txt',
    'artifacts/metabolism/mcf10a_regp20.mat']
CODE_PATHS = ['scripts/run_pten_dusp6_resources.py', 'tests/test_pten_dusp6_resources.py',
    'scripts/run_pten_coupling.py', 'scripts/reproduce_metabolism.py', 'requirements.lock.txt',
    *['src/vhcell/'+name+'.py' for name in ['__init__', 'biosynthesis', 'linear_bounds',
        'rna_biosynthesis', 'joint_resources', 'metabolism', 'expression_amounts',
        'signaling', 'signaling_demand', 'signaling_sparse']]]


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def reference_contracts(proteins, rnas, compatibility, dusp6):
    """Only the two exact canonical/body pairs; source isoforms stay unresolved."""
    protein = proteins['official_protein_records']['NP_000305.3']
    rna = rnas['references']['mature_refseq.fasta']
    mature = compatibility['mature_reference']
    if (protein['reference_id'] != 'NP_000305.3' or protein['length'] != 403
            or len(protein['sequence']) != 403 or dict(Counter(protein['sequence'])) != protein['amino_acid_counts']
            or hashlib.sha256(protein['sequence'].encode()).hexdigest() != protein['sequence_sha256']
            or rna['identifier'] != 'NM_000314.8' or rna['length'] != 8515
            or mature['accession'] != rna['identifier'] or mature['length'] != rna['length']
            or mature['RNA_U_sha256'] != rna['rna_U_sha256']
            or compatibility['source_isoform_or_expression_inferred'] is not False
            or not any(item['start_codon'] == 'AUG' and item['followed_by_stop'] is True
                and item['last_coding_nt_1based']-item['start_nt_1based']+1 == 3*403
                for item in compatibility['canonical403_matches'])):
        raise ValueError('The exact canonical PTEN RNA/protein encoding contract differs')
    if (dusp6['RNA']['reference'] != 'NM_001946.4' or dusp6['RNA']['length'] != 3627
            or dusp6['protein']['reference'] != 'NP_001937.2' or dusp6['protein']['length'] != 381
            or dusp6['native_source_gene'] != 'DUSP6' or dusp6['native_protein_alias'] != 'MKP3'
            or dusp6['source_cell_isoform_resolved'] is not False
            or dusp6['cell_expression_or_maturation_inferred'] is not False
            or dusp6['encoding']['complete_table1_translation_equals_GenBank_annotation_and_MANE_protein'] is not True
            or dusp6['encoding']['GenBank_RNA_body_equals_MANE_reference'] is not True):
        raise ValueError('The exact unresolved-source DUSP6 reference encoding contract differs')
    contracts = [
        {'event': 'PTEN_RNA', 'kind': 'RNA', 'reference': rna['identifier'], 'length': rna['length'],
            'counts': rna['base_counts'], 'sequence_sha256': rna['rna_U_sha256']},
        {'event': 'PTEN_protein', 'kind': 'protein', 'reference': protein['reference_id'], 'length': protein['length'],
            'counts': protein['amino_acid_counts'], 'sequence_sha256': protein['sequence_sha256']},
        {'event': 'DUSP6_RNA', 'kind': 'RNA', 'reference': dusp6['RNA']['reference'], 'length': dusp6['RNA']['length'],
            'counts': dusp6['RNA']['base_counts'], 'sequence_sha256': dusp6['RNA']['RNA_U_sha256']},
        {'event': 'DUSP6_protein', 'kind': 'protein', 'reference': dusp6['protein']['reference'], 'length': dusp6['protein']['length'],
            'counts': dusp6['protein']['amino_acid_counts'], 'sequence_sha256': dusp6['protein']['sequence_sha256']},
    ]
    for reference in contracts:
        if (sum(reference['counts'].values()) != reference['length']
                or any(type(number) is not int or number < 0 for number in reference['counts'].values())
                or (reference['kind'] == 'RNA' and set(reference['counts']) != set('ACGU'))):
            raise ValueError('Exact integer sequence compositions are required')
    return contracts


def objective_scale(reference):
    return reference['length'] if reference['kind'] == 'RNA' else 1


def validate_expression_summary(summary, manifest, plan, plan_sha):
    """Failed/unregistered source runs cannot authorize metabolic admission."""
    if (summary.get('passed') is not True or summary.get('source_reference_code_candidate_unchanged') is not True
            or any(summary.get(key) is not False for key in ['metabolic_allocation_solved',
                'experimental_validation', 'source_cell_isoform_inferred'])
            or summary.get('protocol') != plan or summary.get('plan_sha256') != plan_sha
            or manifest.get('plan_sha256') != plan_sha or plan.get('events') != EVENTS
            or plan.get('duration_seconds') != 86400 or plan.get('recorded_times') != 241
            or tuple(item['name'] for item in plan['conditions']) != CONDITIONS
            or set(summary['conditions']) != set(CONDITIONS)
            or not summary.get('source_and_code_sha256')
            or summary['source_and_code_sha256'] != manifest.get('frozen_source_and_code_sha256')
            or summary['candidate_proof'] != manifest.get('candidate')
            or summary['candidate_proof']['candidate_sha256'] != plan['candidate_sha256']):
        raise ValueError('A successful exact four-owner expression protocol/manifest is required')
    names = [event['name'] for event in EVENTS]
    if (set(plan['birth_rate_ceiling_mol_s']) != set(names)
            or any(not math.isfinite(value) or value <= 0 for value in plan['birth_rate_ceiling_mol_s'].values())
            or any(set(summary['conditions'][name]['events']) != set(names) for name in CONDITIONS)):
        raise ValueError('All four independent source-event bounds and results are required')
    convergence = summary['numerical_convergence']
    if any(not math.isfinite(convergence[key]) or not 0 <= convergence[key] <= 1
            for key in ['all_state_maximum_normalized_error', 'cumulative_maximum_normalized_error']):
        raise ValueError('Expression state/counter convergence must pass before admission')


def validate_pool_review(review, expression_summary, summary_sha, native_path, native_sha):
    """Inherit the independent turnover proof only for this exact source run."""
    pins = {relative(ROOT/path): checksum for path, checksum in review.get('input_and_code_sha256', {}).items()}
    if (review.get('passed') is not True or pins.get(expression_summary) != summary_sha
            or pins.get(native_path) != native_sha or set(review.get('conditions', {})) != set(CONDITIONS)
            or any(set(condition) != {'RNA', 'protein'}
                or any(not isinstance(condition.get(owner), dict) or condition[owner].get('passed') is not True
                    for owner in ['RNA', 'protein']) for condition in review['conditions'].values())):
        raise ValueError('The independent DUSP6 pool review must pass for every exact source condition')


def validate_trace(saved, condition, expression_plan):
    times = np.asarray(saved['times'])
    rates, amounts = [np.asarray(saved[key], dtype=float) for key in ['birth_rate_mol_s', 'cumulative_birth_mol']]
    if (any(saved[key].tolist() != [event[field] for event in EVENTS] for key, field in
            [('event_names', 'name'), ('event_reactions', 'reaction'), ('event_products', 'product')])
            or not np.array_equal(times, np.linspace(0, 86400, 241))
            or rates.shape != (241, 4) or amounts.shape != rates.shape
            or not np.all(np.isfinite(rates)) or not np.all(np.isfinite(amounts))
            or np.any(rates < 0) or np.any(amounts < 0) or np.any(amounts[0] != 0)
            or np.any(np.diff(amounts, axis=0) < -1e-28)):
        raise ValueError('The sealed trace must expose four finite nonnegative independent event amounts/rates')
    final = np.array([condition['events'][event['name']]['cumulative_birth_mol'] for event in EVENTS])
    ceiling = np.array([expression_plan['birth_rate_ceiling_mol_s'][event['name']] for event in EVENTS])
    if (not np.allclose(amounts[-1], final, rtol=1e-13, atol=0)
            or np.any(rates-ceiling > 1e-30+1e-6*ceiling)
            or np.any(amounts-times[:, None]*ceiling > 1e-26+1e-6*times[:, None]*ceiling)):
        raise ValueError('Retained event totals or inherited physical-domain ceilings disagree')
    return {'times': times, 'rates': rates, 'final_birth_mol': amounts[-1]}


def requests_mmol_gdw_h(rates, *, dry_mass_pg):
    rates = np.asarray(rates, dtype=float)
    if rates.shape != (4,) or not np.all(np.isfinite(rates)) or np.any(rates < 0):
        raise ValueError('Exactly four independent finite nonnegative birth rates are required')
    return np.array([mass_flux_from_mol_s(float(rate), dry_mass_pg=dry_mass_pg) for rate in rates])


def resource_ledger(references, amounts):
    amounts = np.asarray(amounts, dtype=float)
    if (amounts.shape != (4,) or not np.all(np.isfinite(amounts)) or np.any(amounts < 0)
            or [reference['event'] for reference in references] != [event['name'] for event in EVENTS]):
        raise ValueError('Each cost must consume its own nonnegative event amount')
    ledger = {}
    for reference, amount in zip(references, amounts):
        entry = {'reference': reference['reference'], 'gross_birth_mol': float(amount)}
        if reference['kind'] == 'RNA':
            entry.update({'NTP_incorporation_mol': {base: count*float(amount) for base, count in reference['counts'].items()},
                'polymerization_PPi_mol': (reference['length']-1)*float(amount)})
        else:
            entry.update({'AA_incorporation_mol': {aa: count*float(amount) for aa, count in reference['counts'].items()},
                'charging_ATP_to_AMP_mol': reference['length']*float(amount),
                'elongation_GTP_to_GDP_mol': 2*(reference['length']-1)*float(amount)})
        ledger[reference['event']] = entry
    return ledger


def relative(path):
    """All registered artifacts stay inside this existing project."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError('Registered inputs/outputs must be within the project')
    return str(resolved.relative_to(ROOT))


def validate_required_pins(plan, inherited_pin_maps):
    required = [*CODE_PATHS, *REFERENCE_PATHS, *METABOLIC_PATHS,
        *[plan[key] for key in ['expression_plan', 'expression_summary', 'expression_manifest', 'pool_review']],
        *[entry['path'] for entry in plan['traces']]]
    if any(path not in plan['input_sha256'] for path in required):
        raise ValueError('Every executed source, reference and retained event trace must be pinned')
    for pins in inherited_pin_maps:
        if any(plan['input_sha256'].get(relative(ROOT/path)) != checksum for path, checksum in pins.items()):
            raise ValueError('Inherited source/review pins must be present with their exact hashes')


def seal_artifacts(directory, contexts):
    """Bind precisely one manifest and four actual endpoint archives/context."""
    expected = {'manifest.json', *[name+'_endpoint_'+str(index)+'.npz' for name in contexts for index in range(4)]}
    entries = list(Path(directory).iterdir())
    if {path.name for path in entries} != expected or any(not path.is_file() or path.is_symlink() for path in entries):
        raise ValueError('The retained manifest/endpoint artifact layout is incomplete or unexpected')
    return {path.name: digest(path) for path in sorted(entries)}


def prepare_protocol(expression_run, expression_plan, pool_review):
    """No LP/ODE work; refuse to freeze until the repaired source run passes."""
    expression_run, expression_plan = ROOT/relative(expression_run), ROOT/relative(expression_plan)
    summary, manifest, source_plan = read(expression_run/'summary.json'), read(expression_run/'manifest.json'), read(expression_plan)
    validate_expression_summary(summary, manifest, source_plan, digest(expression_plan))
    pool_review = ROOT/relative(pool_review)
    pool = read(pool_review)
    validate_pool_review(pool, relative(expression_run/'summary.json'), digest(expression_run/'summary.json'),
        source_plan['native_model_path'], summary['source_and_code_sha256'][source_plan['native_model_path']])
    inputs = {}
    def pin(path, expected=None):
        name = relative(path); actual = digest(ROOT/name)
        if (expected is not None and actual != expected) or (name in inputs and inputs[name] != actual):
            raise ValueError('Source/code/artifact pin conflict: '+name)
        inputs[name] = actual
    for path, checksum in summary['source_and_code_sha256'].items(): pin(ROOT/path, checksum)
    for path, checksum in pool['input_and_code_sha256'].items(): pin(ROOT/path, checksum)
    for path in [expression_plan, expression_run/'summary.json', expression_run/'manifest.json', pool_review,
            *[ROOT/path for path in REFERENCE_PATHS+CODE_PATHS]]: pin(path)
    for filename, checksum in summary['artifact_sha256'].items():
        if Path(filename).name != filename: raise ValueError('Source artifact names must be simple basenames')
        pin(expression_run/filename, checksum)
    references = reference_contracts(*[read(ROOT/path) for path in REFERENCE_PATHS])
    traces = []
    for name in CONDITIONS:
        path = expression_run/(name+'.npz')
        if path.name not in summary['artifact_sha256']: raise ValueError('Successful source lacks a sealed required trace')
        with np.load(path, allow_pickle=False) as archive:
            validate_trace({key: archive[key] for key in archive.files}, summary['conditions'][name], source_plan)
        traces.append({'name': name, 'path': relative(path)})
    for path in METABOLIC_PATHS: pin(ROOT/path)
    return {'schema_version': 1, 'status': 'FROZEN_FOR_REVIEW', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Four separate native PTEN/DUSP6 RNA/protein owners; conditional joint resource admission only, no allocation feedback or kinetic fit.',
        'expression_plan': relative(expression_plan), 'expression_summary': relative(expression_run/'summary.json'),
        'expression_manifest': relative(expression_run/'manifest.json'), 'pool_review': relative(pool_review), 'input_sha256': inputs,
        'events': EVENTS, 'references': references, 'traces': traces,
        'contexts': ['Human2_Ham_QC', 'MCF10A_REGP'], 'dry_mass_pg': 100,
        'birth_rate_ceiling_mol_s': source_plan['birth_rate_ceiling_mol_s'],
        'RNA_resource_compartment': 'n', 'protein_resource_compartment': 'c',
        'objective_policy': 'RNA=reference base count L; protein=explicit scale1. Physical task/delivery flux units stay mmol-event/gDW/h.',
        'admission_policy': 'One common4-task operator and first feasible zero baseline/context; sum(q_i/achieved_endpoint_i)<=1 plus native full-primal and per-owner incremental checks. No componentwise-minimum background or independent per-gene admission.',
        'boundary_policy': 'Only accepted task builders fix MAR13082 biomass and MAR10062 generic protein production0. Other native chemistry/bounds unchanged; broad unmeasured supplies retain their documented limits.',
        'cost_scope': 'Exact full reference RNA bodies as uncapped5PPP cost hypotheses and full reference ORF incorporation with native charging+elongation. No processing, cap/polyA/splicing/export/scanning/folding/recycling costs, physiological isoform assignment or new state owner.',
        'continuous_scope': 'Simultaneous source physical-domain ceiling vector at100pg, not a fit to241samples; inherited expression ceilings require their own nonnegative-pool/source assumptions.',
        'maximum_output_bytes': 5*1024**2, 'maximum_project_bytes': 1024**3,
        'minimum_free_disk_bytes': 1024**3, 'external_timeout_seconds': 900,
        'experimental_validation': False, 'metabolic_feedback': False, 'source_cell_isoform_assigned': False}


def run(protocol_path, expected_sha, output):
    if digest(protocol_path) != expected_sha: raise ValueError('Use the exact independently reviewed registration')
    plan = read(protocol_path)
    if plan['status'] != 'FROZEN_FOR_REVIEW': raise ValueError('A draft is not an executable registration')
    validate_required_pins(plan, [])
    def verify():
        if digest(protocol_path) != expected_sha or any(digest(ROOT/path) != checksum for path, checksum in plan['input_sha256'].items()):
            raise ValueError('A registered source/code/artifact changed')
    verify()
    # Re-authenticate the source before loading metabolic models or solving.
    source, source_plan = read(ROOT/plan['expression_summary']), read(ROOT/plan['expression_plan'])
    validate_expression_summary(source, read(ROOT/plan['expression_manifest']), source_plan, digest(ROOT/plan['expression_plan']))
    validate_pool_review(read(ROOT/plan['pool_review']), plan['expression_summary'], digest(ROOT/plan['expression_summary']),
        source_plan['native_model_path'], source['source_and_code_sha256'][source_plan['native_model_path']])
    validate_required_pins(plan, [source['source_and_code_sha256'], read(ROOT/plan['pool_review'])['input_and_code_sha256']])
    if (plan['events'] != EVENTS or plan['references'] != reference_contracts(*[read(ROOT/path) for path in REFERENCE_PATHS])
            or plan['birth_rate_ceiling_mol_s'] != source_plan['birth_rate_ceiling_mol_s']
            or plan['dry_mass_pg'] != 100 or plan['contexts'] != ['Human2_Ham_QC', 'MCF10A_REGP']):
        raise ValueError('Owner/reference/ceiling/context registration differs from authenticated inputs')
    def disk_guard(extra):
        if (sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra >= plan['maximum_project_bytes']
                or shutil.disk_usage(ROOT).free-extra <= plan['minimum_free_disk_bytes']):
            raise RuntimeError('Project/free-disk budget failed')
    disk_guard(plan['maximum_output_bytes'])
    traces, ledgers = {}, {}
    if plan['traces'] != [{'name': name, 'path': str(Path(plan['expression_summary']).parent/(name+'.npz'))} for name in CONDITIONS]:
        raise ValueError('Only all four sealed expression conditions are admitted')
    for entry in plan['traces']:
        with np.load(ROOT/entry['path'], allow_pickle=False) as archive:
            traces[entry['name']] = validate_trace({key: archive[key] for key in archive.files}, source['conditions'][entry['name']], source_plan)
        ledgers[entry['name']] = resource_ledger(plan['references'], traces[entry['name']]['final_birth_mol'])
    from cobra.util.array import create_stoichiometric_matrix
    from vhcell.biosynthesis import build_protein_task, capacity_endpoints
    from vhcell.rna_biosynthesis import build_rna_task
    from vhcell.joint_resources import prepare_joint_certificate, joint_flux_witness
    spec = importlib.util.spec_from_file_location('accepted_native_loader', ROOT/'scripts/run_pten_coupling.py')
    loader = importlib.util.module_from_spec(spec); spec.loader.exec_module(loader)
    models, medium = loader.load_models()
    output = ROOT/relative(output); output.mkdir(parents=True, exist_ok=False)
    (output/'manifest.json').write_text(json.dumps({'protocol_sha256': expected_sha, 'protocol': plan}, indent=2)+'\n')
    started = time.monotonic(); contexts = {}
    ceiling = requests_mmol_gdw_h([plan['birth_rate_ceiling_mol_s'][event['name']] for event in EVENTS], dry_mass_pg=plan['dry_mass_pg'])
    for context in plan['contexts']:
        union, audits, endpoints = models[context], [], []
        for index, reference in enumerate(plan['references']):
            label = 'PTENDUSP6_'+str(index)
            if reference['kind'] == 'RNA':
                union, audit = build_rna_task(union, reference['counts'], label=label, compartment='n')
                audit = {'translation_reaction': audit['polymerization_reaction'], **audit}
            else: union, audit = build_protein_task(union, reference['counts'], label=label)
            audits.append({'event': reference['event'], 'reference': reference['reference'], **audit})
        for index, (reference, audit) in enumerate(zip(plan['references'], audits)):
            print('Solving four-owner endpoint:', context, reference['event'], flush=True)
            with union:
                for other_index, other in enumerate(audits):
                    if index != other_index:
                        for key in ['translation_reaction', 'delivery_reaction']: union.reactions.get_by_id(other[key]).bounds = (0, 0)
                endpoint = capacity_endpoints(union, audit, objective_scale=objective_scale(reference), compute_upper_bound=reference['kind'] == 'RNA')
            endpoints.append(endpoint)
            if endpoint['capacity'] is not None:
                np.savez_compressed(output/(context+'_endpoint_'+str(index)+'.npz'),
                    ids=np.asarray(endpoint['_reaction_ids']), zero=endpoint['_zero_fluxes'], peak=endpoint['_capacity_fluxes'])
        metadata = [{'audit': audit, 'endpoint': {key: value for key, value in endpoint.items() if not key.startswith('_')}} for audit, endpoint in zip(audits, endpoints)]
        if any(endpoint['capacity'] is None or endpoint['capacity'] <= 0 for endpoint in endpoints):
            contexts[context] = {'passed': False, 'status': 'resolved_positive_endpoint_unavailable', 'tasks': metadata}
            continue
        matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr()
        bounds = np.array([reaction.bounds for reaction in union.reactions])
        certificate = prepare_joint_certificate(endpoints, matrix, bounds)
        continuous = joint_flux_witness(certificate, ceiling, include_fluxes=False)
        controls = {'zero': joint_flux_witness(certificate, np.zeros(4), include_fluxes=False)}
        for index, event in enumerate(EVENTS):
            request = np.zeros(4); request[index] = ceiling[index]
            controls[event['name']+'_only'] = joint_flux_witness(certificate, request, include_fluxes=False)
        checked = []
        for name, trace in traces.items():
            failures, maximum_weight, maximum_balance, maximum_increment = [], 0., 0., 0.
            for index, rates in enumerate(trace['rates']):
                witness = joint_flux_witness(certificate, requests_mmol_gdw_h(rates, dry_mass_pg=plan['dry_mass_pg']), include_fluxes=False)
                if not witness['admitted']:
                    if not failures: failures.append({'sample': index, 'time_seconds': float(trace['times'][index]), 'witness': witness})
                else:
                    maximum_weight = max(maximum_weight, witness['sum_endpoint_weights'])
                    maximum_balance = max(maximum_balance, witness['maximum_balance_residual'])
                    maximum_increment = max(maximum_increment, max(witness['incremental_balance_per_event']))
            checked.append({'condition': name, 'samples': len(trace['rates']), 'all_admitted': not failures,
                'first_failure': failures, 'maximum_weight_sum': maximum_weight,
                'maximum_balance_residual': maximum_balance, 'maximum_incremental_balance_per_event': maximum_increment})
        contexts[context] = {'passed': continuous['admitted'] and all(item['admitted'] for item in controls.values()) and all(item['all_admitted'] for item in checked),
            'tasks': metadata, 'continuous_four_owner_ceiling_request': ceiling.tolist(),
            'continuous_four_owner_witness': continuous, 'static_owner_request_controls': controls,
            'sampled_four_owner_checks': checked}
    verify()
    artifact_sha256 = seal_artifacts(output, plan['contexts'])
    summary = {'protocol': plan, 'protocol_sha256': expected_sha, 'contexts': contexts,
        'artifact_sha256': artifact_sha256,
        'event_cost_ledgers': ledgers, 'Human2_QC_medium': medium,
        'passed': all(item['passed'] for item in contexts.values()), 'source_code_and_prior_outputs_unchanged': True,
        'new_expression_integrations': 0, 'metabolic_feedback_enabled': False, 'experimental_validation': False,
        'wall_seconds': time.monotonic()-started}
    payload = json.dumps(summary, indent=2, allow_nan=False)+'\n'
    if sum(path.stat().st_size for path in output.rglob('*') if path.is_file())+len(payload.encode()) > plan['maximum_output_bytes']:
        raise RuntimeError('Retained-output budget exceeded')
    disk_guard(len(payload.encode())); (output/'summary.json').write_text(payload)
    print(json.dumps({'passed': summary['passed'], 'output': str(output), 'wall_seconds': summary['wall_seconds']}))
    return summary['passed']


def main():
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare'); prepare.add_argument('--expression-run', type=Path, required=True)
    prepare.add_argument('--expression-plan', type=Path, required=True); prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--pool-review', type=Path, required=True)
    execute = commands.add_parser('run'); execute.add_argument('--protocol', type=Path, required=True)
    execute.add_argument('--protocol-sha', required=True); execute.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT: raise ValueError('Run from the project root')
    if args.command == 'prepare':
        plan = prepare_protocol(args.expression_run, args.expression_plan, args.pool_review)
        with (ROOT/relative(args.output)).open('x') as handle: handle.write(json.dumps(plan, indent=2)+'\n')
        print(json.dumps({'protocol': str(args.output), 'sha256': digest(args.output), 'no_LP_or_ODE_run': True}))
    elif not run(args.protocol, args.protocol_sha, args.output): raise SystemExit(1)


if __name__ == '__main__': main()
