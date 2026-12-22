#!/usr/bin/env python3
"""Registered sequence-coherent PTEN cost profiles, without Long cell kinetics."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT/'models/pten_sequence_profile_protocol_v1.json'
PLAN_SHA256 = 'faf04947fb2780b1033b01ad1ef8e763e7c6083b34b97a02cd3c1164ceceeb16'
RATE_ASSUMPTION = 'native_effective_birth_rates_cost_only'
CANONICAL = 'NP_000305.3'
LONG = 'NP_001291646.4'
CANONICAL_RNA = 'NM_000314.8'
LONG_RNA = 'NM_001304717.5'
SPAN = 'NC_000010.11:87863625-87971930'
MAX_OUTPUT = 10*1024**2


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def declared_profiles():
    pairs = [('canonical_body', CANONICAL, CANONICAL_RNA, CANONICAL_RNA),
             ('canonical_span_cost', CANONICAL, CANONICAL_RNA, SPAN),
             ('RefSeq_Long_body_cost', LONG, LONG_RNA, LONG_RNA)]
    return [{'name': name, 'protein_reference': protein, 'mature_rna_reference': mature,
             'RNA_cost_reference': cost, 'rate_assumption': RATE_ASSUMPTION,
             'source_cell_isoform_assigned': False} for name, protein, mature, cost in pairs]


def reference_library(protein_report, rna_report, compatibility):
    """Keep the new 8514-base vector separate from the accepted 8515-base body."""
    proteins = []
    for identifier in [CANONICAL, LONG]:
        record = protein_report['official_protein_records'][identifier]
        if (record['reference_id'] != identifier or len(record['sequence']) != record['length']
                or hashlib.sha256(record['sequence'].encode()).hexdigest() != record['sequence_sha256']
                or dict(Counter(record['sequence'])) != record['amino_acid_counts']):
            raise ValueError('Protein sequence/count identity differs from the sealed reference')
        proteins.append({**{key: record[key] for key in ['reference_id', 'length', 'sequence_sha256']},
                         'amino_acid_counts': dict(record['amino_acid_counts'])})
    costs = []
    for key, kind in [('mature_refseq.fasta', 'mature_body_5PPP'),
                      ('genomic_span_refseq.fasta', 'genomic_span_perfect_yield_hypothesis')]:
        record = rna_report['references'][key]
        costs.append({'reference_id': record['identifier'], 'length': record['length'],
            'RNA_U_sha256': record['rna_U_sha256'], 'base_counts': dict(record['base_counts']),
            'cost_basis': kind, 'mature_rna_reference': CANONICAL_RNA})
    record = compatibility['authorized_counterpart']
    costs.append({'reference_id': record['accession'], 'length': record['length'],
        'RNA_U_sha256': record['RNA_U_sha256'], 'base_counts': dict(record['base_counts']),
        'cost_basis': 'mature_body_5PPP', 'mature_rna_reference': LONG_RNA})
    if ([item['reference_id'] for item in costs] != [CANONICAL_RNA, SPAN, LONG_RNA]
            or any(set(item['base_counts']) != set('ACGU')
                   or sum(item['base_counts'].values()) != item['length'] for item in costs)):
        raise ValueError('Exact versioned RNA cost references are required')
    return proteins, costs


def gate_profiles(profiles, proteins, costs, compatibility, protein_report, rna_report):
    """Authenticate encoding pairs separately from a precursor cost hypothesis.

    This permits only the three registered reference profiles. In particular,
    the genomic span is never translated or passed off as a mature transcript.
    The source event streams remain independent; this gate imposes no equality
    between transcript and protein birth counts.
    """
    expected_proteins, expected_costs = reference_library(protein_report, rna_report, compatibility)
    if proteins != expected_proteins or costs != expected_costs:
        raise ValueError('A reference vector was substituted or changed')
    names = [profile['name'] for profile in profiles]
    if len(names) != len(set(names)):
        raise ValueError('Profile names must be unique')
    pmap = {item['reference_id']: index for index, item in enumerate(proteins)}
    rmap = {item['reference_id']: index for index, item in enumerate(costs)}
    resolved = []
    for profile in profiles:
        pid, mature, cost_id = [profile[key] for key in ['protein_reference', 'mature_rna_reference', 'RNA_cost_reference']]
        if (profile.get('rate_assumption') != RATE_ASSUMPTION
                or profile.get('source_cell_isoform_assigned') is not False
                or pid not in pmap or cost_id not in rmap):
            raise ValueError('Only declared cost-reference semantics and supported identities are allowed')
        protein, cost = proteins[pmap[pid]], costs[rmap[cost_id]]
        if mature != cost['mature_rna_reference']:
            raise ValueError('RNA cost basis and mature RNA identity were conflated')
        if (pid, mature) == (CANONICAL, CANONICAL_RNA):
            evidence = compatibility['mature_reference']
            matches = compatibility['canonical403_matches']
            if (evidence['accession'] != mature or evidence['length'] != costs[0]['length']
                    or evidence['RNA_U_sha256'] != costs[0]['RNA_U_sha256']
                    or not any(x['start_codon'] == 'AUG' and x['followed_by_stop'] is True
                               and x['last_coding_nt_1based']-x['start_nt_1based']+1 == 3*protein['length'] for x in matches)):
                raise ValueError('Canonical mature RNA lacks the sealed complete encoding match')
            convention, mature_length = 'canonical_AUG_table1', evidence['length']
        elif (pid, mature, cost_id) == (LONG, LONG_RNA, LONG_RNA):
            evidence = compatibility['authorized_counterpart']
            match = evidence['Long576_reference_checks'][LONG]['literal_table1']
            if (evidence['accession'] != mature or evidence['protein_id'] != pid
                    or evidence['GenBank_annotated_translation_equals_retained_RefSeq_Long'] is not True
                    or match['exact_reference_match'] is not True or match['mismatches']
                    or match['followed_by_stop'] is not True or match['start_codon'] != 'CUG'
                    or match['initiation_convention'] != 'table1_no_initiation_override'
                    or match['translated_length'] != protein['length']
                    or match['translated_sequence_sha256'] != protein['sequence_sha256']
                    or '(pos:326..328,aa:Leu)' not in evidence['transl_except_annotations']):
                raise ValueError('Long mature RNA lacks its exact RefSeq CUG/Leu encoding evidence')
            convention, mature_length = 'RefSeq_CUG_Leu_transl_except', evidence['length']
        else:
            raise ValueError('This RNA/protein pair is outside the registered supported profiles')
        resolved.append({**profile, 'protein_index': pmap[pid], 'RNA_index': rmap[cost_id],
            'mature_rna_length': mature_length, 'RNA_cost_length': cost['length'],
            'RNA_cost_basis': cost['cost_basis'], 'encoding_convention': convention,
            'interpretation': 'Sequence-coherent reference costs at native effective event rates; no source-cell isoform or Long initiation/localization kinetics assigned.'})
    return resolved


def profile_request(profile, protein_q, rna_q):
    """Two independent birth owners; existing RNA permits qRNA=0 with qP>0."""
    if any(not math.isfinite(value) or value < 0 for value in [protein_q, rna_q]):
        raise ValueError('Finite nonnegative independent event requests are required')
    pi, ri = profile.get('protein_index'), profile.get('RNA_index')
    if (type(pi) is not int or type(ri) is not int or not 0 <= pi < 2 or not 0 <= ri < 3
            or profile.get('protein_reference') != [CANONICAL, LONG][pi]
            or profile.get('RNA_cost_reference') != [CANONICAL_RNA, SPAN, LONG_RNA][ri]):
        raise ValueError('Resolved event indices must preserve their exact reference identities')
    requested = [0.]*5
    requested[pi] = protein_q
    requested[2+ri] = rna_q
    return requested


def build_plan():
    """Freeze authoritative existing assets; this function performs no LP/ODE."""
    required = {
        'results/pten_sequence_compatibility_v2.json': '93b5fdddd1fe3791e899fb2497816f3fb71d2ec9bc513597b8d08c2cbb0d98bd',
        'results/pten_isoforms.json': '808d1db8377b1683b386f2e85c1779829d6ab4baa7f98cf5afa418d42251e187',
        'results/pten_transcription_feasibility.json': '4f460ac92a44999bec6916eca1fe98f7e7944f9489220c85283a31070b98cbaf',
        'models/pten_joint_resource_protocol_v1.json': 'e8b978be7e281a0705424633c495dc07a2a596aa55d0c2a2eb311aaf119e1f2d',
        'results/pten_joint_resources_v1_reference_review.json': '9633b7eb6e8f6a395b42874acf737a18bc05711e6016937c5d8f66c02efb5ed9',
    }
    if any(digest(ROOT/path) != sha for path, sha in required.items()):
        raise ValueError('The sealed authority or prior registration changed')
    read = lambda path: json.loads((ROOT/path).read_text())
    compatibility, protein, rna = [read(path) for path in list(required)[:3]]
    prior_plan = read('models/pten_joint_resource_protocol_v1.json')
    prior = read('runs/pten_joint_resources_v1/summary.json')
    prior_review = read('results/pten_joint_resources_v1_reference_review.json')
    if (prior['protocol'] != prior_plan or not prior['passed_joint_chemical_numerical_checks']
            or digest(ROOT/'runs/pten_joint_resources_v1/summary.json') != prior_review['reviewed_summary_sha256']
            or digest(ROOT/'runs/pten_joint_resources_v1/manifest.json') != prior_review['reviewed_manifest_sha256']):
        raise ValueError('Prior joint result is not the accepted registered result')
    inputs = {**prior_plan['input_sha256'], **required}
    for path, sha in compatibility['input_sha256'].items():
        path = Path(path)
        relative = str(path.relative_to(ROOT)) if path.is_absolute() else str(path)
        if digest(ROOT/relative) != sha:
            raise ValueError('Compatibility source asset changed: '+relative)
        inputs[relative] = sha
    for path in ['runs/pten_joint_resources_v1/summary.json', 'runs/pten_joint_resources_v1/manifest.json']:
        inputs[path] = digest(ROOT/path)
    proteins, costs = reference_library(protein, rna, compatibility)
    profiles = declared_profiles()
    gate_profiles(profiles, proteins, costs, compatibility, protein, rna)
    return {'schema_version': 1,
        'scope': 'Three sequence-coherent reference COST profiles at native effective PTEN birth rates; not a validated Long cell or physiological allocation model.',
        'registration_timing': 'After the sealed compatibility/earlier cost-superset results; before any new 2protein/3RNA operator endpoints. No new ODE or experimental target fitting.',
        'input_sha256': inputs, 'protein_references': proteins, 'RNA_cost_references': costs, 'profiles': profiles,
        'protein_bound_mol_s': prior_plan['protein_bound_mol_s'], 'RNA_bound_mol_s': prior_plan['rna_bound_mol_s'],
        'dry_mass_pg': 100, 'RNA_compartment': 'n',
        'ownership': 'One protein event stream AND one independent RNA event stream. References choose costs only. SPARCED remains the sole biological RNA/protein state writer.',
        'Long_qualification': 'Literal RefSeq CUG/Leu convention and matched NM_001304717.5; native rates are a cost-only timing hypothesis. No source-cell assignment, eIF2A mechanism, localization, processing or functional equivalence inferred.',
        'span_qualification': 'Mature identity stays NM_000314.8; NC_000010.11 span is a distinct perfect-yield/zero-delay incorporation-cost hypothesis, not direct translation or a reconstructed splicing map.',
        'excluded_profile': 'P60484-2 remains unmatched at residue65; earlier independent cost-sensitivity certificates are unchanged, not reclassified as expression profiles.',
        'certificate': 'Fresh common2protein+3RNA operator and pure endpoints. For each discrete profile require qProtein/cProtein + qRNA/cRNA<=1 and full joint witness checks. This is an inner feasibility region, not an optimal frontier.',
        'cost_scope': 'Native charging plus elongation lower bound; uncapped RNA5PPP reference polymer. No extra processing, scanning, cap/polyA/splicing/export/abortive/readthrough/recycling costs or credits.',
        'maximum_output_bytes': MAX_OUTPUT, 'external_timeout_seconds': 900,
        'maximum_project_bytes': 1024**3, 'minimum_free_disk_bytes': 1024**3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-plan', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare_plan:
        prepared = json.dumps(build_plan(), indent=2)+'\n'
        with PLAN_PATH.open('x') as handle:
            handle.write(prepared)
        print(json.dumps({'plan': str(PLAN_PATH), 'sha256': digest(PLAN_PATH), 'no_LP_or_ODE_run': True}))
        return
    if args.output is None or digest(PLAN_PATH) != PLAN_SHA256:
        raise ValueError('A fresh output path and the exact registered plan are required')
    plan = json.loads(PLAN_PATH.read_text())
    if any(digest(ROOT/path) != sha for path, sha in plan['input_sha256'].items()):
        raise ValueError('A pinned input changed')
    read = lambda path: json.loads((ROOT/path).read_text())
    compatibility, protein, rna = [read('results/'+name) for name in
        ['pten_sequence_compatibility_v2.json', 'pten_isoforms.json', 'pten_transcription_feasibility.json']]
    profiles = gate_profiles(plan['profiles'], plan['protein_references'], plan['RNA_cost_references'], compatibility, protein, rna)
    if len(profiles) != 3 or len(plan['protein_references']) != 2 or len(plan['RNA_cost_references']) != 3:
        raise ValueError('Exactly the registered discrete profile/operator set is required')
    budget = plan['maximum_output_bytes']
    project_bytes = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if (project_bytes+budget >= plan['maximum_project_bytes']
            or shutil.disk_usage(ROOT).free-budget <= plan['minimum_free_disk_bytes']):
        raise RuntimeError('Project/free-disk budgets do not permit this bounded run')
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    sys.path.insert(0, str(ROOT/'src'))
    import numpy as np
    from cobra.util.array import create_stoichiometric_matrix
    from vhcell.biosynthesis import build_protein_task, capacity_endpoints, mass_flux_from_mol_s
    from vhcell.rna_biosynthesis import build_rna_task
    from vhcell.joint_resources import prepare_joint_certificate, joint_flux_witness
    loader = ROOT/'scripts/run_pten_coupling.py'
    spec = importlib.util.spec_from_file_location('prior_metabolic_loader', loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = [Path(__file__).resolve(), Path(__file__).resolve().with_name('run_pten_coupling.py'),
            ROOT/'scripts/reproduce_metabolism.py', ROOT/'tests/test_pten_sequence_profiles.py',
            ROOT/'requirements.lock.txt', *sorted((ROOT/'src/vhcell').glob('*.py'))]
    code_hashes = {str(p.relative_to(ROOT)): digest(p) for p in code}
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {'plan_sha256': PLAN_SHA256, 'input_sha256': plan['input_sha256'], 'code_sha256': code_hashes}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    models, medium = module.load_models()
    qP = mass_flux_from_mol_s(plan['protein_bound_mol_s'], dry_mass_pg=plan['dry_mass_pg'])
    qR = mass_flux_from_mol_s(plan['RNA_bound_mol_s'], dry_mass_pg=plan['dry_mass_pg'])
    result = {}
    for context, native in models.items():
        union, audits = native, []
        for i, reference in enumerate(plan['protein_references']):
            union, audit = build_protein_task(union, reference['amino_acid_counts'], label='SeqPTEN_P'+str(i))
            audits.append({'kind': 'protein', 'reference': reference['reference_id'], **audit})
        for i, reference in enumerate(plan['RNA_cost_references']):
            union, audit = build_rna_task(union, reference['base_counts'], label='SeqPTEN_R'+str(i), compartment='n')
            audits.append({'kind': 'RNA_cost', 'reference': reference['reference_id'],
                           'translation_reaction': audit['polymerization_reaction'], **audit})
        endpoints = []
        for i, audit in enumerate(audits):
            print('Solving fresh profile endpoint:', context, audit['reference'], flush=True)
            with union:
                for j, other in enumerate(audits):
                    if i != j:
                        for key in ['translation_reaction', 'delivery_reaction']:
                            union.reactions.get_by_id(other[key]).bounds = (0, 0)
                endpoint = capacity_endpoints(union, audit)
            if endpoint['capacity'] is None or endpoint['capacity'] <= 0:
                raise ValueError('A fresh profile endpoint lacks a resolved positive capacity')
            endpoints.append(endpoint)
            np.savez_compressed(args.output/(context+'_endpoint_'+str(i)+'.npz'),
                ids=np.asarray(endpoint['_reaction_ids']), zero=endpoint['_zero_fluxes'], peak=endpoint['_capacity_fluxes'])
        matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr()
        bounds = np.asarray([r.bounds for r in union.reactions])
        certificate = prepare_joint_certificate(endpoints, matrix, bounds)
        checks = []
        for profile in profiles:
            cases = {}
            for name, rates in [('both_births', (qP, qR)), ('RNA_birth_off', (qP, 0)),
                                ('protein_birth_off', (0, qR)), ('zero_births', (0, 0))]:
                witness = joint_flux_witness(certificate, profile_request(profile, *rates), include_fluxes=False)
                if not witness['admitted']:
                    raise ValueError('Registered profile failed its joint inner certificate: '+profile['name'])
                cases[name] = witness
            checks.append({'profile': profile, 'cases': cases})
        result[context] = {'tasks': [{'audit': a, 'endpoint': {k: v for k, v in e.items() if not k.startswith('_')}}
                                   for a, e in zip(audits, endpoints)], 'profiles': checks}
    if (digest(PLAN_PATH) != PLAN_SHA256 or any(digest(ROOT/p) != h for p, h in plan['input_sha256'].items())
            or any(digest(ROOT/p) != h for p, h in code_hashes.items())):
        raise ValueError('A source, prior artifact or implementation changed during the experiment')
    summary = {'protocol': plan, 'resolved_profiles': profiles, 'metabolism': result,
        'continuous_bound_requests_mmol_gDW_h_at100pg': {'protein': qP, 'RNA': qR},
        'Human2_QC_medium': medium, 'passed_sequence_coherent_cost_profile_checks': True,
        'source_files_and_prior_artifacts_unchanged': True, 'new_ODE_runs': 0,
        'Long_cell_model_validated': False, 'independent_experimental_validation': False,
        'wall_seconds': time.monotonic()-start}
    payload = json.dumps(summary, indent=2, allow_nan=False)+'\n'
    sizes = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    if sizes+len(payload.encode()) > budget or shutil.disk_usage(ROOT).free <= plan['minimum_free_disk_bytes']:
        raise RuntimeError('The bounded profile output/free-disk budget was exceeded')
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+len(payload.encode()) >= plan['maximum_project_bytes']:
        raise RuntimeError('The project budget was exceeded')
    (args.output/'summary.json').write_text(payload)
    print(json.dumps({'passed': True, 'wall_seconds': summary['wall_seconds'], 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
