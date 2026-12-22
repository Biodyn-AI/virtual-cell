"""One conditional historical PTEN reference pair on two fixed resource contexts.

The accepted public composition/encoding receipts supply costs, not a new cell
isoform assignment. Native model construction and LP imports occur only in run
after registration, approvals, resource checks and a saved pre-model manifest.
"""
import argparse
from copy import deepcopy
import gc
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'pten_historical_pair_resources_v2'
POLICY = 'results/resource_budget_phase_v80.json'
RESULT = 'results/'+PHASE+'.json'
ARTIFACT_DIRECTORY = 'artifacts/'+PHASE
ARTIFACT_CAP = 3670016
PHASE_CAP = 4194304
RESULT_CAP = 32768
CONTEXTS = ('Human2_Ham_QC', 'MCF10A_REGP')
SHAPES = {'Human2_Ham_QC': [8376, 12752], 'MCF10A_REGP': [4801, 6666]}
EVENTS = ('PTEN_RNA', 'PTEN_protein')
KINDS = ('RNA', 'protein')
LABELS = ('HistPTEN_RNA', 'HistPTEN_P')
Q_RNA = 1.08e-26
Q_PROTEIN = 2.771042906883228e-25
RNA_SHA = '146dca027f4a3bcb025cd93f5bffa2d42596e5abe622a8eb25f891868c9979f4'
PROTEIN_SHA = '6e4a26bc8f5540c841a1bbe1b1d7352af4f2b10dd2fee8823be8fa3ae2caf4d1'
RNA_COUNTS = dict(A=2562, C=1490, G=1637, U=2825)
AA_COUNTS = dict(A=55, C=10, D=35, E=38, F=28, G=27, H=18, I=24, K=38,
    L=40, M=10, N=25, P=41, Q=22, R=38, S=47, T=24, V=29, W=2, Y=25)
COMPARISON_CHECKS = (('pten_long_vs_CUGMet', True),
    ('pten_long_vs_retained_UniProt', False), ('pten_long_vs_literal_RefSeq', False),
    ('s6k_displayed_vs_p85', True), ('s6k_isoform5_vs_p70', False))
HISTORICAL = 'results/unisave_historical_isoforms_v2.json'
COMPARISON = 'results/historical_reference_comparison_v1.json'
COMPARISON_CLOSURE = 'results/historical_reference_comparison_preservation_v1.json'
PRIOR_PLAN = 'models/pten_sequence_profile_protocol_v1.json'
PRIOR_RESULT = 'runs/pten_sequence_profiles_v1/summary.json'
PRIOR_REVIEW = 'runs/first_coupling_audit/sequence_profile_retained_validation_v1.json'
FAILED_V1_CLOSURE = 'results/pten_historical_pair_resources_preservation_v1.json'
FAILED_V1_EXIT = 'runs/pten_historical_pair_resources_v1_exit.json'
MEDIUM_HELPER = 'scripts/reproduce_metabolism.py'
WATCHDOG = 'scripts/supervise_lm_payloads.py'
CPU_HELPER = 'scripts/launch_cytoplasmic_resources_v2.py'
AUTHOR_FILES = ('scripts/run_pten_historical_pair_resources_v2.py',
    'tests/test_pten_historical_pair_resources_v2.py',
    'docs/PTEN_HISTORICAL_PAIR_RESOURCES_V2_PLAN.md')
ROOT_PRODUCER = 'code_history/review_pten_historical_pair_resources_root_v2.py'
SAVED_PRODUCER = 'code_history/review_pten_historical_pair_resources_saved_v2.py'
APPROVALS = ('results/pten_historical_pair_resources_root_review_v2.json',
    'results/pten_historical_pair_resources_prelaunch_review_v2.json')
ARTIFACT_NAMES = ('manifest.json', *[context+suffix for context in CONTEXTS
    for suffix in ('_csr.npz', '_bounds.npy', '_operator.json', '_RNA.json',
        '_RNA_zero.npy', '_RNA_peak.npy', '_protein.json', '_protein_zero.npy', '_protein_peak.npy')])
MONITOR_FILES = tuple('runs/'+PHASE+suffix for suffix in ('_launch.json', '_controller.log', '_exit.json'))
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/pten_historical_pair_resources_saved_review_v2.json',
    'models/pten_historical_pair_resources_draft_v2.json',
    'models/pten_historical_pair_resources_v2.json', *APPROVALS, RESULT,
    'results/pten_historical_pair_resources_preservation_v2.json',
    *(ARTIFACT_DIRECTORY+'/'+name for name in ARTIFACT_NAMES), *MONITOR_FILES)
FIXED_PINS = {
    POLICY: '1865dc04bfa1e09bc2b0697bdee4968bd541ef324d594d2825ff240faba0c908',
    HISTORICAL: '7d437f94e3325357cc8c900ed80d86cba006f5b0a3c026cf19a634ccadda7dc5',
    COMPARISON: '02065973833d7f2864d94f8be4dee58faf2ab2173a20952baf54019bfb8f4489',
    COMPARISON_CLOSURE: '654c7657e10f7bf391a0dc2855c1d203a00eb23b76edbf935b200518f3ac8e5c',
    PRIOR_PLAN: 'faf04947fb2780b1033b01ad1ef8e763e7c6083b34b97a02cd3c1164ceceeb16',
    PRIOR_RESULT: 'd871e9e02544c6828cbf4fc22b87fe8f36ecc5f2a27fa3db9245aafc7a75b24e',
    PRIOR_REVIEW: '986062d452c9df3ee9a36ca40031d396baf375529635b9d6e25b850a49af6597',
    'artifacts/metabolism/human2.xml': 'dc0efd8009a8b680bde7040440f2e3592027dd118833445092ebd8d7bc425ddf',
    'artifacts/metabolism/mcf10a_regp20.mat': '308b9acab0fe921be614d65a88aeba3cd15a71e799c45ca36592727ec6e5587b',
    'artifacts/metabolism/human2_tasks.txt': 'd0c58503fc44d1eb49ea1b89f4cc90930a06bcd2c3972083c0986cfb126a0f18',
    MEDIUM_HELPER: '0f7939a10aed27c0f78a5160f5ea1ea8c94857b055117f1e218c8fec18544b52',
    'src/vhcell/biosynthesis.py': 'b2b2b0fb1cab21fd2621cb0aec9994aea62a806641e6b97ac891ed49e3363664',
    'src/vhcell/rna_biosynthesis.py': '925927da784feb66cdf36765e1135e5da36dc3e9cb684e52415b4ae2181c8adf',
    'src/vhcell/joint_resources.py': 'c978a907b78b8a408d4e5ec6b3e563d157b05bf5ad1154d98fa6ebc125aa01eb',
    'src/vhcell/metabolism.py': 'e18b4e62adfae40167b9e12b8034dbde263d926a2c328e99b774edc9a7e9806b',
    'scripts/run_python.py': 'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    'requirements.lock.txt': '094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    WATCHDOG: '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d',
    CPU_HELPER: '0d11c233949a3431798f6bce1fdbb1c163f8e9b4112284b7e4436f33d38a07b5',
    FAILED_V1_CLOSURE: '219e2a5592b32c24cc3e0b30973dc6be31013217d08c0721008eff5658584090',
    FAILED_V1_EXIT: '1f199eb5b7660a7bf65d2afb8372126f6e20315838f83cc5e54e6b8d5dee91b4',
}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
LIMITS = {'CPU_seconds': 240, 'whole_wall_seconds': 300, 'RSS_bytes': 3221225472,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944,
    'CPU_affinity': [0], 'core_limit': 0, 'GLPK_seconds_per_solve': 60,
    'maximum_LP_calls': 8, 'child_wall_seconds': 285, 'cleanup_grace_seconds': 5}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    def pairs(rows):
        output = {}
        for key, value in rows:
            require(key not in output, 'DUPLICATE_JSON_KEY')
            output[key] = value
        return output
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def failure_record(code, error):
    message = str(error).encode('utf-8', errors='replace')
    return {'code': code, 'exception_type': type(error).__name__,
        'message': message[:512].decode('utf-8', errors='ignore'),
        'message_truncated': len(message) > 512,
        'message_sha256': hashlib.sha256(message).hexdigest()}


def reference_contracts(historical, comparison, prior):
    """Consume public identity/count receipts only; never decode a sequence body."""
    require(all(historical.get(key) is True for key in
        ('passed', 'audit_completed', 'all_requested_identities_resolved'))
        and comparison.get('passed') is True and comparison.get('prior_failed_V1_preserved') is True,
        'ACCEPTED_REFERENCE_RECEIPTS')
    facts = comparison['facts']
    require(facts.get('passed') is True and len(facts['checks']) == 5, 'ACCEPTED_COMPARISON')
    for row, (name, expected) in zip(facts['checks'], COMPARISON_CHECKS):
        require(row['name'] == name and row['passed'] is True
            and row['expected_equal'] is expected and row['observed_equal'] is expected,
            'NAMED_COMPARISON_PRESERVED')
    pair = facts['reference_pair']
    expected_pair = {'RNA_reference': 'NM_001304717.5', 'RNA_nt': 8514,
        'protein_reference': 'P60484-2@entry166', 'protein_aa': 576,
        'CDS_body_start_nt': 326, 'CDS_body_end_nt': 2053, 'start_codon': 'CUG',
        'following_stop_codon': 'UGA', 'following_stop_start_nt': 2054,
        'following_stop_end_nt': 2056, 'initiation_convention': 'CUG_initiator_Met_override',
        'sequence_compatible_under_declared_convention': True,
        'cell_initiation_or_isoform_usage_inferred': False, 'new_paired_cost_certified': False}
    require(pair == expected_pair and facts['checks'][0]['left']['sequence_sha256'] == PROTEIN_SHA
        and facts['checks'][0]['right']['sequence_sha256'] == PROTEIN_SHA,
        'CONDITIONAL_CUG_MET_ENCODING')
    parent = historical['parents']['P60484']
    targets = [row for row in parent['isoforms'] if row['IsoId'] == 'P60484-2']
    require(parent['entryVersion'] == 166 and len(targets) == 1
        and targets[0]['status'] == 'resolved', 'UNIQUE_HISTORICAL_TARGET')
    protein = targets[0]['sequence']
    require(protein == {'aa_count': 576, 'aa_composition': AA_COUNTS,
        'sequence_sha256': PROTEIN_SHA}
        and all(type(value) is int for value in protein['aa_composition'].values()),
        'HISTORICAL_PROTEIN_COMPOSITION')
    matches = [row for row in prior['RNA_cost_references'] if row['reference_id'] == 'NM_001304717.5']
    require(len(matches) == 1 and matches[0] == {'reference_id': 'NM_001304717.5',
        'length': 8514, 'RNA_U_sha256': RNA_SHA, 'base_counts': RNA_COUNTS,
        'cost_basis': 'mature_body_5PPP', 'mature_rna_reference': 'NM_001304717.5'}
        and all(type(value) is int for value in matches[0]['base_counts'].values()),
        'MATCHED_8514_RNA_COST')
    require(type(prior['dry_mass_pg']) in (int, float) and prior['dry_mass_pg'] == 100
        and prior['RNA_compartment'] == 'n' and prior['RNA_bound_mol_s'] == Q_RNA
        and prior['protein_bound_mol_s'] == Q_PROTEIN, 'UNCHANGED_COST_TIMING_HYPOTHESIS')
    return [dict(event=EVENTS[0], kind='RNA', reference='NM_001304717.5', length=8514,
        counts=dict(RNA_COUNTS), sequence_sha256=RNA_SHA, compartment='n',
        cost_basis='mature_body_5PPP'), dict(event=EVENTS[1], kind='protein',
        reference='P60484-2@entry166', length=576, counts=dict(AA_COUNTS),
        sequence_sha256=PROTEIN_SHA, compartment='c', initiation_convention='CUG_initiator_Met_override')]


def cost_ledger(references):
    require([row['event'] for row in references] == list(EVENTS), 'OWNER_ORDER')
    return [{'NTP': dict(references[0]['counts']), 'PPi': references[0]['length']-1},
        {'AA': dict(references[1]['counts']), 'charging_ATP_to_AMP': references[1]['length'],
         'elongation_GTP_to_GDP': 2*(references[1]['length']-1)}]


def request_controls():
    # Exact declared 100pg conversion factor; the input rates remain binary64
    # values from the old registered cost-timing hypothesis, not new source U.
    rna, protein = Q_RNA*3.6e16, Q_PROTEIN*3.6e16
    return [{'name': name, 'requested': q} for name, q in (
        ('both_births', [rna, protein]), ('RNA_birth_off', [0., protein]),
        ('protein_birth_off', [rna, 0.]), ('zero_births', [0., 0.]))]


def verify_map(mapping):
    for name, checksum in mapping.items():
        path = ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
            and digest(path) == checksum, 'PUBLIC_PIN')


def merge_pins(output, mapping):
    for name, checksum in mapping.items():
        require(name not in output or output[name] == checksum, 'CONFLICTING_PUBLIC_PIN')
        output[name] = checksum


def failed_v1_history():
    """Preserve the RSS-stopped V1 as failed; never fabricate its absent result."""
    pins = {name: FIXED_PINS[name] for name in (FAILED_V1_CLOSURE, FAILED_V1_EXIT)}
    verify_map(pins)
    closed, ended = [read(ROOT/name) for name in (FAILED_V1_CLOSURE, FAILED_V1_EXIT)]
    require(closed['schema'] == 'pten_historical_pair_resources_failure_preservation_v1'
        and all(closed.get(key) is True for key in ('preservation_passed',
            'independent_public_byte_preservation_peer_passed', 'nominal_independent_receipt_absent',
            'all_input_pins_unchanged'))
        and all(closed.get(key) is False for key in ('source_stage_passed', 'worker_result_exists',
            'held_saved_checker_main_run', 'independent_numerical_replay_performed',
            'biological_or_numeric_feasibility_certified'))
        and closed['operator_or_endpoint_files_returned'] == 0 and closed['artifact_files_preserved'] == 1
        and closed['owned_descendants_remaining'] == []
        and closed['exit_sha256'] == FIXED_PINS[FAILED_V1_EXIT], 'FAILED_V1_PRESERVATION')
    require(ended['passed'] is False and ended['all_input_pins_unchanged'] is True
        and ended['summary_sha256'] is None and ended['owned_descendants_remaining'] == []
        and ended['stop_reason'] == 'ValueError: OWNED_AGGREGATE_RSS_CAP'
        and ended['aggregate_RSS_peak_bytes'] > 1073741824
        and ended['controller_returncode'] == -15, 'FAILED_V1_RSS_STOP')
    merge_pins(pins, {name: row['sha256'] for name, row in closed['entries'].items()})
    verify_map(pins)
    require(all((ROOT/name).stat().st_size == row['bytes'] for name, row in closed['entries'].items()),
        'FAILED_V1_ENTRY_BYTES')
    for name in closed['absent_registered_postrun_paths']:
        path = ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts
            and not path.exists() and not path.is_symlink(), 'FAILED_V1_ABSENCES')
    prior_plan = 'models/pten_historical_pair_resources_v1.json'
    require(prior_plan in pins, 'FAILED_V1_PROFILE_PIN')
    old = read(ROOT/prior_plan)
    merge_pins(pins, old['input_sha256'])
    merge_pins(pins, old['approval_sha256'])
    verify_map(pins)
    return pins


def source_evidence():
    """Authenticate direct public receipts before following their public maps."""
    names = (HISTORICAL, COMPARISON, COMPARISON_CLOSURE, PRIOR_PLAN, PRIOR_RESULT, PRIOR_REVIEW)
    pins = failed_v1_history()
    merge_pins(pins, {name: FIXED_PINS[name] for name in names})
    verify_map(pins)
    closure = read(ROOT/COMPARISON_CLOSURE)
    require(all(closure.get(key) is True for key in
        ('preservation_passed', 'source_stage_passed', 'independent_replay_passed'))
        and closure['result_sha256'] == FIXED_PINS[COMPARISON], 'ACCEPTED_COMPARISON_CLOSURE')
    merge_pins(pins, {name: row['sha256'] for name, row in closure['entries'].items()})
    verify_map(pins)
    comparison_plan = read(ROOT/'models/historical_reference_comparison_v1.json')
    merge_pins(pins, comparison_plan['input_sha256'])
    merge_pins(pins, comparison_plan['approval_sha256'])
    verify_map(pins)
    historical_closure_name = 'results/unisave_historical_isoforms_preservation_v2.json'
    require(historical_closure_name in pins, 'PINNED_HISTORICAL_CLOSURE')
    historical_closure = read(ROOT/historical_closure_name)
    require(all(historical_closure.get(key) is True for key in
        ('preservation_passed', 'source_stage_passed', 'independent_replay_passed',
         'all_requested_identities_resolved', 'failed_V1_remains_false'))
        and historical_closure['result_sha256'] == FIXED_PINS[HISTORICAL], 'HISTORICAL_PRESERVATION')
    merge_pins(pins, {name: row['sha256'] for name, row in historical_closure['entries'].items()})
    verify_map(pins)
    prior, prior_result, prior_review = [read(ROOT/name) for name in (PRIOR_PLAN, PRIOR_RESULT, PRIOR_REVIEW)]
    require(prior_result['protocol'] == prior and prior_review['plan_sha256'] == FIXED_PINS[PRIOR_PLAN]
        and prior_review['summary_sha256'] == FIXED_PINS[PRIOR_RESULT]
        and prior_review['all_44_input_and_code_pins_match'] is True
        and prior_result['passed_sequence_coherent_cost_profile_checks'] is True,
        'ACCEPTED_OLD_THREE_PROFILES')
    merge_pins(pins, prior['input_sha256'])
    verify_map(pins)
    return pins


def contracts():
    source_evidence()
    refs = reference_contracts(read(ROOT/HISTORICAL), read(ROOT/COMPARISON), read(ROOT/PRIOR_PLAN))
    return {'schema': 'pten_historical_pair_resource_contract_v1', 'references': refs,
        'event_order': list(EVENTS), 'labels': list(LABELS), 'contexts': list(CONTEXTS),
        'operator_shapes': SHAPES, 'objective_scales': [8514, 576],
        'birth_bounds_mol_s': dict(zip(EVENTS, (Q_RNA, Q_PROTEIN))),
        'dry_mass_pg': 100, 'conversion_mmol_gDW_h_per_mol_cell_s': 36000000000000000,
        'controls': request_controls(), 'per_event_costs': cost_ledger(refs),
        'demand_scope': 'Prior PTEN-profile native-effective cost-timing hypothesis; independent RNA/protein owners.',
        'RNA_scope': 'Nuclear uncapped5primePPP reference-base incorporation; no cap/polyA/splicing/export overhead.',
        'protein_scope': 'Native charging once plus elongation lower bound; no scanning/initiation/termination/processing overhead.',
        'omitted_non_AUG_initiation_cost_is_zero_claimed': False,
        'new_cell_isoform_usage_or_initiation_inferred': False, 'kinetic_parameters_changed': False,
        'physiological_growth_or_feedback_validated': False, 'accepted_81_gene_envelope_extended': False,
        'old_three_profiles_modified': False, 'RNA_and_protein_births_forced_equal': False,
        'LP_scope': 'Achieved numerical-feasible endpoints and common-polytope inner witnesses; no dual/global-optimum claim.'}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': PHASE_CAP,
        'maximum_result_bytes': RESULT_CAP, 'independent_saved_review_maximum_bytes': 81920,
        'result_path': RESULT, 'new_private_bytes': 0, 'limits': LIMITS,
        'artifact_directory': ARTIFACT_DIRECTORY, 'maximum_artifact_bytes': ARTIFACT_CAP,
        'optional_artifact_paths': [ARTIFACT_DIRECTORY+'/'+name for name in ARTIFACT_NAMES],
        'monitor_caps': dict(zip(MONITOR_FILES, (2048, 8192, 8192))),
        'endpoint_pairs': 4, 'LP_solves_maximum': 8, 'joint_controls': 8,
        'scope': 'One additive conditional historical PTEN-Long/RNA8514 reference-cost certificate, without biological state/kinetic changes.'}


def require_plan(plan, frozen=True):
    require(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT', 'FROZEN')
        and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))), 'PLAN')
    if frozen:
        require(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def authenticate(plan):
    require(all(plan['input_sha256'].get(name) == checksum for name, checksum in FIXED_PINS.items()), 'FIXED_PINS')
    verify_map(plan['input_sha256'])
    source_evidence()


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    require(all(read(ROOT/name).get('passed') is True for name in APPROVALS), 'APPROVAL_FAILED')


def artifact_snapshot(directory):
    directory = Path(directory)
    if not directory.exists():
        require(not directory.is_symlink(), 'ARTIFACT_ALIAS')
        return {}
    require(directory.is_dir() and not directory.is_symlink()
        and directory.resolve() == directory and directory.stat().st_mode & 0o777 == 0o700,
        'ARTIFACT_DIRECTORY')
    records = {}
    for path in directory.iterdir():
        st = path.lstat()
        require(path.name in ARTIFACT_NAMES and path.is_file() and not path.is_symlink()
            and st.st_nlink == 1 and st.st_uid == os.getuid() and st.st_mode & 0o777 == 0o600,
            'REGISTERED_EXCLUSIVE_ARTIFACT')
        records[path.name] = {'bytes': st.st_size, 'sha256': digest(path)}
    require(sum(row['bytes'] for row in records.values()) <= ARTIFACT_CAP, 'ARTIFACT_CAP')
    return records


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = PHASE_CAP-code+sum(row['remaining_bytes'] for name, row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    memory = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    require(0 <= code <= PHASE_CAP and project+future < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-sum(policy['new_private_caches'].values()) >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes']
        and usage.ru_utime+usage.ru_stime < LIMITS['CPU_seconds'], 'RESOURCES')
    artifact_snapshot(ROOT/ARTIFACT_DIRECTORY)
    return {'phase_bytes': code, 'project_bytes': project,
        'root_free_bytes': shutil.disk_usage(ROOT).free, 'MemAvailable_bytes': memory,
        'remaining_project_reserve_bytes': future}


def write_exclusive(path, payload):
    path = Path(path)
    require(path.parent.resolve() == path.parent and not path.is_symlink(), 'OUTPUT_ALIAS')
    if path.parent == ROOT/ARTIFACT_DIRECTORY:
        require(path.name in ARTIFACT_NAMES and sum(p.stat().st_size for p in path.parent.iterdir()
            if p.is_file())+len(payload) <= ARTIFACT_CAP, 'ARTIFACT_WRITE_RESERVE')
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    # A short write is failed evidence. Keep its exact prefix; never overwrite,
    # unlink, retry a solver, or invent a complete artifact after a write error.
    with os.fdopen(descriptor, 'wb') as stream:
        if stream.write(payload) != len(payload):
            raise OSError('SHORT_OUTPUT_WRITE')
        stream.flush()
        os.fsync(stream.fileno())
    return {'bytes': len(payload), 'sha256': digest(path)}


def save_array(path, values):
    values = np.asarray(values)
    require(values.dtype.kind in 'biuf' and values.nbytes <= 2097152, 'NUMERIC_ARRAY')
    stream = io.BytesIO()
    np.lib.format.write_array(stream, values, version=(1, 0), allow_pickle=False)
    return write_exclusive(path, stream.getvalue())


def save_operator(directory, context, matrix, bounds, reaction_ids, metabolite_ids, audits,
                  protocol_sha, metadata_sha):
    from scipy.sparse import csr_array, csr_matrix
    require(context in CONTEXTS and isinstance(matrix, (csr_array, csr_matrix))
        and matrix.dtype == np.dtype('<f8') and matrix.has_canonical_format
        and matrix.shape == (len(metabolite_ids), len(reaction_ids))
        and len(set(reaction_ids)) == len(reaction_ids) and len(set(metabolite_ids)) == len(metabolite_ids)
        and np.isfinite(matrix.data).all(), 'CANONICAL_OPERATOR')
    bounds = np.asarray(bounds, dtype='<f8')
    require(bounds.shape == (len(reaction_ids), 2) and np.isfinite(bounds).all()
        and np.all(bounds[:, 0] <= bounds[:, 1]), 'FINITE_BOUNDS')
    hashes = {'reaction_order_sha256': contract_digest(reaction_ids),
        'metabolite_order_sha256': contract_digest(metabolite_ids),
        'bounds_sha256': hashlib.sha256(bounds.tobytes()).hexdigest(),
        'CSR_sha256': hashlib.sha256(matrix.data.astype('<f8').tobytes()
            +matrix.indices.astype('<u4').tobytes()+matrix.indptr.astype('<u4').tobytes()).hexdigest(),
        'audits_sha256': contract_digest(audits)}
    metadata = {'schema': 'pten_historical_pair_operator_v1', 'context': context,
        'shape': list(matrix.shape), 'reaction_ids': list(reaction_ids), 'metabolite_ids': list(metabolite_ids),
        'audits': audits, 'hashes': hashes, 'protocol_sha256': protocol_sha,
        'metadata_contract_sha256': metadata_sha}
    stream = io.BytesIO()
    np.savez_compressed(stream, data=matrix.data.astype('<f8'), indices=matrix.indices.astype('<u4'),
        indptr=matrix.indptr.astype('<u4'), shape=np.asarray(matrix.shape, dtype='<i8'))
    write_exclusive(Path(directory)/(context+'_csr.npz'), stream.getvalue())
    save_array(Path(directory)/(context+'_bounds.npy'), bounds)
    write_exclusive(Path(directory)/(context+'_operator.json'), encoded(metadata))
    return metadata


def save_endpoint(directory, context, kind, endpoint):
    require(context in CONTEXTS and kind in KINDS, 'ENDPOINT_OWNER')
    name = context+'_'+kind
    observed = {}
    # Persist every vector exposed by the held helper before caller assessment.
    # Internal vectors not returned by that helper are explicitly unavailable.
    for role, key in (('zero', '_zero_fluxes'), ('peak', '_capacity_fluxes')):
        if key in endpoint:
            observed[role] = save_array(Path(directory)/(name+'_'+role+'.npy'), endpoint[key])
    public = {key: value for key, value in endpoint.items() if not key.startswith('_')}
    if 'exact_fixed_zero_elimination' in public:
        public['exact_fixed_zero_elimination'] = {key: {'count': len(ids), 'ordered_IDs_SHA256': contract_digest(ids)}
            for key, ids in public['exact_fixed_zero_elimination'].items()}
    record = {'schema': 'pten_historical_pair_endpoint_v1', 'context': context, 'kind': kind,
        'endpoint': public, 'observed_arrays': observed,
        'unreturned_solver_internal_vectors_preserved': False}
    write_exclusive(Path(directory)/(name+'.json'), encoded(record))
    return record


def load_context(context):
    """One native model at a time; no import/call is made during metadata use."""
    import cobra
    import scipy.io
    require(context in CONTEXTS, 'CONTEXT')
    if context == CONTEXTS[0]:
        model = cobra.io.read_sbml_model(str(ROOT/'artifacts/metabolism/human2.xml'))
        spec = importlib.util.spec_from_file_location('held_pten_human2_medium', ROOT/MEDIUM_HELPER)
        medium = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(medium)
        report = medium.apply_hams_regression_medium(model, ROOT/'artifacts/metabolism/human2_tasks.txt')
        require(not report['unresolved'], 'HUMAN2_QC_MEDIUM')
        return model, report
    values = scipy.io.loadmat(str(ROOT/'artifacts/metabolism/mcf10a_regp20.mat'),
        variable_names=['GP_model_20perc_bounds'])
    return cobra.io.mat.from_mat_struct(values['GP_model_20perc_bounds'], model_id='GP_model_20perc_bounds'), None


def build_union(native, references):
    from vhcell.biosynthesis import build_protein_task
    from vhcell.rna_biosynthesis import build_rna_task
    require([row['event'] for row in references] == list(EVENTS), 'OWNER_ORDER')
    union, rna = build_rna_task(native, references[0]['counts'], label=LABELS[0], compartment='n')
    rna = {'kind': 'RNA', 'reference': references[0]['reference'],
        'translation_reaction': rna['polymerization_reaction'], **rna}
    union, protein = build_protein_task(union, references[1]['counts'], label=LABELS[1])
    protein = {'kind': 'protein', 'reference': references[1]['reference'], **protein}
    return union, [rna, protein]


def evaluate_context(context, references, directory, protocol_sha, metadata_sha, progress):
    from cobra.util.array import create_stoichiometric_matrix
    from vhcell.biosynthesis import capacity_endpoints
    from vhcell.joint_resources import prepare_joint_certificate, joint_flux_witness
    native, medium = load_context(context)
    union, audits = build_union(native, references)
    del native
    gc.collect()
    matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr()
    matrix.sort_indices()
    bounds = np.asarray([reaction.bounds for reaction in union.reactions], dtype='<f8')
    ids = [reaction.id for reaction in union.reactions]
    metabolites = [metabolite.id for metabolite in union.metabolites]
    require(list(matrix.shape) == SHAPES[context], 'COMMON_TWO_TASK_SHAPE')
    metadata = save_operator(directory, context, matrix, bounds, ids, metabolites, audits, protocol_sha, metadata_sha)
    progress.update(operator_metadata_sha256=contract_digest(metadata), operator_hashes=metadata['hashes'],
        operator_shape=list(matrix.shape), endpoints=[], controls=[], passed=False, Human2_QC_medium=medium)
    endpoints = []
    for index, (kind, audit) in enumerate(zip(KINDS, audits)):
        print('Solving fresh historical PTEN endpoint:', context, kind, flush=True)
        with union:
            other = audits[1-index]
            for key in ('translation_reaction', 'delivery_reaction'):
                union.reactions.get_by_id(other[key]).bounds = (0, 0)
            endpoint = capacity_endpoints(union, audit, objective_scale=references[index]['length'], compute_upper_bound=False)
        row = save_endpoint(directory, context, kind, endpoint)
        progress['endpoints'].append({'kind': kind, 'artifact': context+'_'+kind+'.json',
            'capacity': row['endpoint']['capacity'], 'certificate_status': row['endpoint']['certificate_status'],
            'helper_exposed_vectors': sorted(row['observed_arrays'])})
        require(endpoint['capacity'] is not None and endpoint['capacity'] > 1e-7
            and endpoint['certificate_status'] == 'numerical_endpoint_certificate', 'UNRESOLVED_ENDPOINT')
        endpoints.append(endpoint)
    certificate = prepare_joint_certificate(endpoints, matrix, bounds)
    for control in request_controls():
        witness = joint_flux_witness(certificate, control['requested'], include_fluxes=False)
        progress['controls'].append({'name': control['name'], 'report': witness})
        require(witness['admitted'] is True, 'JOINT_CONTROL_REJECTED')
    progress['passed'] = True
    # Do not retain the native solver graph into the next context. Numeric
    # returns are already immutable public files and compact progress metadata.
    del endpoints, certificate, union, matrix
    gc.collect()


def write_result(path, report):
    payload = encoded(report)
    if len(payload) > RESULT_CAP:
        keys = ('schema', 'protocol_sha256', 'metadata_contract_sha256', 'input_sha256',
            'approval_sha256', 'artifact_journal')
        report = {key: report.get(key) for key in keys}
        report.update(passed=False, failure={'code': 'RESULT_CAP'}, full_candidate_bytes=len(payload),
            full_candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(report)
    require(len(payload) <= RESULT_CAP, 'BOUNDED_RESULT')
    write_exclusive(path, payload)
    return report


def run(protocol, expected_sha):
    started = time.monotonic()
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (240, 240))
    sys.path.insert(0, str(ROOT/'src'))
    require(digest(protocol) == expected_sha, 'PROTOCOL_SHA')
    plan = read(protocol)
    require_plan(plan)
    authenticate(plan)
    verify_approvals(plan)
    metadata = contracts()
    require(contract_digest(metadata) == plan['metadata_contract_sha256'], 'CONTRACT_SHA')
    directory = ROOT/ARTIFACT_DIRECTORY
    require(not directory.exists() and not directory.is_symlink() and not (ROOT/RESULT).exists()
        and not (ROOT/RESULT).is_symlink(), 'FRESH_STAGE')
    resources(plan, prelaunch=True)
    directory.mkdir(mode=0o700)
    report = {'schema': 'pten_historical_pair_resources_result_v2', 'passed': False, 'failure': None,
        'protocol_sha256': expected_sha, 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'reference_rows': metadata['references'], 'per_event_costs': metadata['per_event_costs'],
        'contexts': {}, 'artifact_journal': {}, 'all_public_pins_unchanged_after': False,
        'prior_three_profiles_unchanged': True, 'native_effective_cost_timing_hypothesis': True,
        'new_cell_initiation_or_isoform_usage_inferred': False, 'kinetic_parameters_changed': False,
        'accepted_81_gene_envelope_extended': False, 'new_ODE_runs': 0, 'HTTP_calls': 0,
        'unreturned_solver_internal_vectors_preserved': False}
    report.update(prior_failed_V1_source_stage_passed=False,
        prior_failed_V1_closure_sha256=FIXED_PINS[FAILED_V1_CLOSURE],
        prior_failed_V1_worker_result_absent=True, prior_failed_V1_numerical_replay_performed=False)
    try:
        manifest = {'schema': 'pten_historical_pair_pre_model_manifest_v1', 'protocol_sha256': expected_sha,
            'metadata_contract_sha256': plan['metadata_contract_sha256'], 'input_sha256': plan['input_sha256'],
            'approval_sha256': plan['approval_sha256'], 'contract': metadata}
        identity = write_exclusive(directory/'manifest.json', encoded(manifest))
        report['pre_model_manifest_sha256'] = identity['sha256']
        for context in CONTEXTS:
            resources(plan)
            report['contexts'][context] = {}
            evaluate_context(context, metadata['references'], directory, expected_sha,
                plan['metadata_contract_sha256'], report['contexts'][context])
            require(time.monotonic()-started < LIMITS['whole_wall_seconds'], 'WALL_LIMIT')
        require(set(path.name for path in directory.iterdir()) == set(ARTIFACT_NAMES), 'COMPLETE_ARTIFACT_SET')
        report['artifact_journal'] = artifact_snapshot(directory)
        authenticate(plan)
        verify_approvals(plan)
        resources(plan, extra=len(encoded(report)))
        report['all_public_pins_unchanged_after'] = True
        report['passed'] = True
    except Exception as error:
        report.update(passed=False, failure=failure_record('RESOURCE_CERTIFICATE_FAILURE', error))
    finally:
        try:
            report['artifact_journal'] = artifact_snapshot(directory)
        except Exception as error:
            report.update(passed=False, failure=report['failure'] or {'code': 'ARTIFACT_SNAPSHOT_FAILURE'},
                artifact_snapshot_failure=failure_record('ARTIFACT_SNAPSHOT_FAILURE', error))
        try:
            authenticate(plan)
            verify_approvals(plan)
            report['all_public_pins_unchanged_after'] = True
        except Exception as error:
            report.update(passed=False, all_public_pins_unchanged_after=False,
                failure=report['failure'] or {'code': 'PUBLIC_PRESERVATION_FAILURE'},
                preservation_failure=failure_record('PUBLIC_PRESERVATION_FAILURE', error))
    report['elapsed_seconds'] = time.monotonic()-started
    saved = write_result(ROOT/RESULT, report)
    print(json.dumps({'passed': saved['passed'], 'result_sha256': digest(ROOT/RESULT)}))
    return saved['passed']


def held_module(name, path):
    """Only the registered watchdog/CPU utilities are imported by the parent."""
    require(path in (WATCHDOG, CPU_HELPER) and digest(ROOT/path) == FIXED_PINS[path], 'WATCHDOG_SOURCE_PIN')
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launch(protocol, expected_sha):
    """Supervise exactly one registered worker, preserving its partial returns."""
    started = time.monotonic()
    require(digest(protocol) == expected_sha, 'PROTOCOL_SHA')
    plan = read(protocol)
    require_plan(plan)
    authenticate(plan)
    verify_approvals(plan)
    require(not any((ROOT/name).exists() or (ROOT/name).is_symlink()
        for name in (*MONITOR_FILES, ARTIFACT_DIRECTORY, RESULT)), 'FRESH_STAGE')
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    watch = held_module('held_pten_watchdog', WATCHDOG)
    cpu = held_module('held_pten_cpu_tree', CPU_HELPER)
    peak_rss, peak_cpu = [0], [0.]
    last_resources, last_authentication = [0.], [0.]
    snapshot = {}

    def probe(prelaunch=False, force=False):
        resident = 0
        for pid in [os.getpid(), *[row['pid'] for row in watch.owned_descendants()]]:
            try:
                resident += int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError, ProcessLookupError):
                pass
        peak_rss[0] = max(peak_rss[0], resident)
        peak_cpu[0] = max(peak_cpu[0], cpu.owned_cpu_seconds(watch))
        require(peak_rss[0] <= LIMITS['RSS_bytes'], 'OWNED_AGGREGATE_RSS_CAP')
        require(peak_cpu[0] <= LIMITS['CPU_seconds'], 'OWNED_CUMULATIVE_CPU_CAP')
        now = time.monotonic()
        if force or now-last_authentication[0] >= 2:
            require(digest(protocol) == expected_sha, 'PROTOCOL_CHANGED')
            # The full public evidence graph includes large retained hashes.
            # It is checked before/after the run, while live probes bind only
            # the frozen protocol/policy/worker/watchdog and CPU-guard sources.
            verify_map({name: plan['input_sha256'][name]
                for name in (POLICY, AUTHOR_FILES[0], WATCHDOG, CPU_HELPER)})
            last_authentication[0] = now
        if force or now-last_resources[0] >= 1:
            snapshot.clear()
            snapshot.update(resources(plan, prelaunch=prelaunch))
            last_resources[0] = now

    probe(prelaunch=True, force=True)
    command = [str(ROOT/'.venv/bin/python'), '-B', str(ROOT/'scripts/run_python.py'), '-B',
        str(ROOT/AUTHOR_FILES[0]), '--run', str(protocol), '--sha256', expected_sha]
    launch_record = {'schema': 'pten_historical_pair_launch_v2', 'command': command,
        'protocol_sha256': expected_sha, 'approval_sha256': plan['approval_sha256'],
        'resources_before': dict(snapshot), 'native_model_called_by_parent': False}
    require(len(encoded(launch_record)) <= 2048, 'LAUNCH_CAP')
    write_exclusive(ROOT/MONITOR_FILES[0], encoded(launch_record))
    try:
        outcome = watch.supervised(command, ROOT/MONITOR_FILES[1],
            wall_seconds=LIMITS['child_wall_seconds'], grace_seconds=LIMITS['cleanup_grace_seconds'],
            probe=probe, log_cap=8192)
    except Exception as error:
        outcome = {'passed': False, 'controller_returncode': None,
            'stop_reason': 'SUPERVISOR_EXCEPTION', 'supervisor_failure': failure_record('SUPERVISOR_EXCEPTION', error)}
    outcome.update(protocol_sha256=expected_sha, approval_sha256=plan['approval_sha256'],
        launch_sha256=digest(ROOT/MONITOR_FILES[0]), all_input_pins_unchanged=False,
        aggregate_RSS_peak_bytes=peak_rss[0], cumulative_owned_CPU_peak_seconds=peak_cpu[0],
        resources_before=launch_record['resources_before'], resources_after=dict(snapshot),
        summary_sha256=None, owned_descendants_remaining=watch.owned_descendants())
    try:
        probe(force=True)
        authenticate(plan)
        verify_approvals(plan)
        require(not outcome['owned_descendants_remaining'], 'OWNED_DESCENDANTS_REMAIN')
        require(time.monotonic()-started < LIMITS['whole_wall_seconds'], 'WHOLE_WALL_LIMIT')
        require((ROOT/RESULT).is_file() and not (ROOT/RESULT).is_symlink(), 'WORKER_RESULT_ABSENT')
        saved = read(ROOT/RESULT)
        outcome['summary_sha256'] = digest(ROOT/RESULT)
        require(saved.get('passed') is True and saved['protocol_sha256'] == expected_sha
            and saved['all_public_pins_unchanged_after'] is True, 'WORKER_RESULT_FAILED')
        outcome['all_input_pins_unchanged'] = True
        outcome['resources_after'] = dict(snapshot)
    except Exception as error:
        outcome.update(passed=False, final_check_failure=failure_record('FINAL_CHECK_FAILURE', error))
        # Even a failed worker result is retained and sealed, without implying
        # that a missing summary or unavailable solver vector ever existed.
        if (ROOT/RESULT).is_file() and not (ROOT/RESULT).is_symlink():
            outcome['summary_sha256'] = digest(ROOT/RESULT)
        try:
            require(digest(protocol) == expected_sha, 'PROTOCOL_CHANGED')
            authenticate(plan)
            verify_approvals(plan)
            outcome['all_input_pins_unchanged'] = True
        except Exception:
            pass
    outcome['whole_wall_seconds'] = time.monotonic()-started
    payload = encoded(outcome)
    current = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())
    # Failure receipts retain hard byte caps while avoiding a repeated failed
    # live guard preventing the very record of that guard from being written.
    require(len(payload) <= 8192 and current+len(payload) <= PHASE_CAP, 'EXIT_RECEIPT_CAP')
    write_exclusive(ROOT/MONITOR_FILES[2], payload)
    print(json.dumps({'passed': outcome['passed'], 'exit_sha256': digest(ROOT/MONITOR_FILES[2])}))
    return outcome['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run')
    mode.add_argument('--launch')
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    action = launch if args.launch else run
    raise SystemExit(0 if action(ROOT/(args.launch or args.run), args.sha256) else 1)
