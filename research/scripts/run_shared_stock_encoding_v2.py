"""One exact41-record reference batch; source roles remain unvalidated.

Import/profile validation is lazy. Actual static input parsing occurs only in
contracts(), which root authorizes separately before preparing a frozen plan.
The sole HTTP request exists only in the approved run branch.
"""
import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vhcell.shared_stock_encoding_v2 import (OWNER_SPECS, REFERENCE_PAIRS, REFERENCE_CONTRACT_SHA256,
    ZERO_RNA_INDICES, contract_digest, coding_tools, select_shared_owners, prove_shared_births, extend_event_order)

PHASE = 'shared_stock_encoding_v2'
RUN_DIRECTORY = 'runs/'+PHASE
PRIVATE = Path('/home/ubuntu/.cache/vhcell-shared-stock-encoding-v2')
PRIVATE_CAP = 3145728
BODY_LIMIT = 2097152
POLICY = 'results/resource_budget_phase_v49.json'
MANE = 'results/mane_sequence_audit.json'
REGISTRY = 'results/expression_birth_registry_v1.json'
SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
ZERO_PROOF = 'results/source_invariant_registry_v1.json'
OLD_PROFILE = 'models/cytoplasmic_resources_v2.json'
TRANSPORT_HELPER = 'scripts/run_cytoplasmic_encoding_v1.py'
URL = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?'+urllib.parse.urlencode({
    'db': 'nuccore', 'id': ','.join(pair[1] for pair in REFERENCE_PAIRS), 'rettype': 'gb', 'retmode': 'text'})
APPROVALS = ('results/shared_stock_encoding_root_review_v2.json',
    'results/shared_stock_encoding_prelaunch_review_v2.json')
LIMITS = {'CPU_seconds': 60, 'child_wall_seconds': 120, 'whole_wall_seconds': 150,
    'RSS_bytes': 536870912, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
FIXED = {
    POLICY: '796c22ed14f0f21e7836c0d3cb85cd980c7c426b4cc4765a491853aece0643dd',
    MANE: 'd26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
    REGISTRY: '43f896582f635ab14984197958e3eb37720c135dd159210f98489181c0af36f4',
    SOURCE: 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    ZERO_PROOF: '8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327',
    OLD_PROFILE: '7e7279c8c64ce5c798b6960e8c0659854755038e9442a653d0f002954eb1842d',
    TRANSPORT_HELPER: '9d94eec4922219ad3e8c054573a9b947c5728b860407450ae4f860d970d72188',
    'src/vhcell/cytoplasmic_encoding.py': '374a0a9936869efda9d7f08ffdb2bd2190f8f9c8f60b1a9aa9baa3688c1029c0',
    'src/vhcell/expression_snapshot.py': '40ba102af5b052fc280ff6fffba1e7215c89c7599127705af7823e3abd5bf080',
    'src/vhcell/expression_registry.py': '3ff8f25327e1007237bf561e436359c2a93f072a78016dc1faaa6a0099216c6a',
    'scripts/audit_pten_compatibility.py': 'd110f24bc4cd7164109b0be1fa4d82adb9448022ee809db2bba51c0067e82f60',
    'src/vhcell/shared_stock_encoding.py': '283720052e377edaf77c74c21ba6c2301b2fb8f4e66e56fd64ee22722f6b615b',
    'tests/test_shared_stock_encoding.py': 'f17dc820ac90fd46c3dc1994e4d4f4ec110334815718a8ae9011475f27573762',
    'scripts/run_shared_stock_encoding_v1.py': 'ed913b66bb2c67eb09296ff3529c1380ff653d57cc1a357e3ff6804d67c0edea',
    'tests/test_shared_stock_encoding_worker_v1.py': '28cb2d0afb1ba82b5467f84fed17df18b221f5c174298bf66d84c54d6fbc627a',
    'docs/SHARED_STOCK_ENCODING_PLAN.md': '7c658c1820caa0a22d3e872403f7119dd104fea2d264d9694ee5405fe38ed5ba',
    'scripts/launch_shared_stock_encoding_v1.py': '564fae4848ea9b69a7e19cc535e6ab34e6ec81045b6dd0df26922f9bdb8f3644',
    'tests/test_shared_stock_encoding_launcher_v1.py': '733e965572d37553ed062f40dd9a9ff5796d2f55b8f5215c3c5e7f4fb2c3e3b9',
    'code_history/review_shared_stock_encoding_root_v1.py': '1aaf83ba1292388227f530d5fa204084252a815b6bb993e1b1e3f8bdde0e482f',
    'results/shared_stock_static_failure_v1.json': '45ca8f074ff065086fb29995ba6cc832b180fd224a3acdcd63510d86586e3107',
    'results/shared_stock_static_history_v1.json': '18c49e7f5bd600afd71e4bc4bc0b907c2106dc465160ae8236c52dbe070e82b5',
}
INPUTS = (*FIXED, 'src/vhcell/__init__.py', 'src/vhcell/shared_stock_encoding_v2.py',
    'tests/test_shared_stock_encoding_v2.py', 'scripts/run_shared_stock_encoding_v2.py',
    'tests/test_shared_stock_encoding_worker_v2.py', 'docs/SHARED_STOCK_ENCODING_V2_PLAN.md',
    'scripts/launch_shared_stock_encoding_v2.py', 'tests/test_shared_stock_encoding_launcher_v2.py',
    'code_history/review_shared_stock_encoding_root_v2.py',
    'scripts/run_python.py', 'scripts/supervise_lm_payloads.py', 'requirements.lock.txt')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def body(value):
    return (json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n').encode()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def transport_tools():
    if digest(ROOT/TRANSPORT_HELPER) != FIXED[TRANSPORT_HELPER]:
        raise ValueError('Immutable generic transport helper changed')
    return load(ROOT/TRANSPORT_HELPER, 'accepted_reference_transport_only')


def read_response(response, sink, limit=BODY_LIMIT):
    return transport_tools().read_response(response, sink, limit=limit)


def require_http(meta):
    if (meta['status'] != 200 or meta['final_URL'] != URL or not meta['body_complete']
            or meta['header_value_oversized'] or meta['headers']['Content-Encoding'] not in (None, '', 'identity')
            or meta['headers']['Content-Length'] not in (None, str(meta['body_bytes']))):
        raise ValueError('Complete exact identity HTTP200 required; no redirects/retries/transformation')


def profile_contract():
    """Constants only: no XML, ledger, source-profile or response activation."""
    return {'schema': PHASE, 'run_directory': RUN_DIRECTORY, 'limits': dict(LIMITS),
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': PRIVATE_CAP},
        'maximum_code_bytes': 393216, 'project_output_caps': {'manifest.json': 8192, 'summary.json': 131072},
        'source_contract': {'url': URL, 'maximum_requests': 1, 'body_limit': BODY_LIMIT,
            'sentinel_bytes': 1, 'redirects': False, 'automatic_retries': False, 'encoding_transformation': False,
            'retained_records': 41, 'response_order_used_for_identity': False},
        'selection_contract': {'owners': [list(spec) for spec in OWNER_SPECS],
            'reference_contract_sha256': REFERENCE_CONTRACT_SHA256, 'shared_stocks': 17,
            'accepted_first80_profile': OLD_PROFILE, 'accepted_first80_profile_sha256': FIXED[OLD_PROFILE],
            'accepted_selected80_rate_data_sha256': '7b8b68e7d7dd38a4bd350ccb88ecf87b07bcfbf1126f4e639e472b29fa498900',
            'rate_arrays_read_or_generated': False, 'old40_selector_modified': False,
            'functional_stock_identity_validated': False, 'stock_origin_fractions_assigned': False,
            'full_count_contract_location': 'One copy in summary metadata; profiles bind its SHA only'},
        'prior_preparation': {'phase': 'shared_stock_encoding_v1', 'static_metadata_intake_passed': False,
            'DRAFT_created': False, 'HTTP_calls': 0, 'source_or_references_repaired': False,
            'failure_ledger': 'results/shared_stock_static_failure_v1.json',
            'additive_history_ledger': 'results/shared_stock_static_history_v1.json',
            'correction': 'Query selected-RNA species membership before strict birth validation; unrelated repeated native references remain untouched.'},
        'encoding_contract': 'Same-row exact NM/NP; one ordinary complete standard-code CDS, AUG/stop, annotated translation and wholeRNA/protein MANE hashes/counts. No variant/alternative/latest repair, processing costs, cell isoform or downstream shared-stock function assignment.'}


def require_plan(plan, frozen=True):
    if (any(plan.get(key) != value for key, value in profile_contract().items())
            or set(plan.get('input_sha256', {})) != set(INPUTS)
            or plan.get('status') not in ('DRAFT', 'FROZEN')
            or not re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', '')))
            or not isinstance(plan.get('phase_files'), list)
            or len(plan['phase_files']) != len(set(plan['phase_files']))
            or any(Path(name).is_absolute() or '..' in Path(name).parts for name in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json', RUN_DIRECTORY+'/summary.json'} <= set(plan['phase_files'])):
        raise ValueError('Exact shared-reference contract and complete phase inventory required')
    if frozen and (plan['status'] != 'FROZEN' or set(plan.get('approval_sha256', {})) != set(APPROVALS)):
        raise ValueError('Fresh frozen root and peer approvals required')


def verify_fixed():
    for name, checksum in FIXED.items():
        path = ROOT/name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT) or digest(path) != checksum:
            raise ValueError('Fixed source/code/reference bytes changed: '+name)


def authenticate(plan):
    if any(plan['input_sha256'].get(name) != checksum for name, checksum in FIXED.items()):
        raise ValueError('Fixed source/reference/policy pin differs')
    for name, checksum in plan['input_sha256'].items():
        path = ROOT/name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT) or digest(path) != checksum:
            raise ValueError('Direct shared-reference input changed: '+name)


def contracts():
    """Authorized static intake only; never called by import/profile validation."""
    verify_fixed()  # Authenticate all bytes before parsing or old-selector lookup.
    mane, registry, old = read(ROOT/MANE), read(ROOT/REGISTRY), read(ROOT/OLD_PROFILE)
    if (old.get('status') != 'FROZEN' or old.get('schema') != 'cytoplasmic_resources_v2'
            or len(old.get('event_order', [])) != 80 or len(set(old['event_order'])) != 80):
        raise ValueError('Exact accepted eighty-event source contract required first')
    old_selector = load(ROOT/'src/vhcell/expression_snapshot.py', 'unchanged_single_writer_selector')
    old_owners = old_selector.eligible_owners(registry, mane)
    if len(old_owners) != 40 or tuple(owner['index'] for owner in old_owners) != old_selector.ELIGIBLE_INDICES:
        raise ValueError('The old forty single-writer selection must remain exact')
    _, old_events = old_selector.event_orders(registry, old_owners)
    if [event['name'] for event in old_events] != old['event_order']:
        raise ValueError('Accepted old80 event order differs; no policy weakening')
    owners = select_shared_owners(registry, mane)
    refs = coding_tools().contracts_from_ledger(mane, REFERENCE_PAIRS)
    if contract_digest(refs) != REFERENCE_CONTRACT_SHA256:
        raise ValueError('Exact same-row41 sequence/count contracts required')
    proof = prove_shared_births((ROOT/SOURCE).read_bytes(), registry, owners)
    zeros = read(ROOT/ZERO_PROOF)
    if (zeros.get('passed') is not True or zeros.get('source_sha256') != FIXED[SOURCE]
            or tuple(zeros.get('zero_transcription_indices', [])) != ZERO_RNA_INDICES):
        raise ValueError('Accepted exact zero-RNA source registry required')
    extended, order = extend_event_order(old_events, owners)
    overlap = [owner['gene'] for owner in owners if owner['index'] in ZERO_RNA_INDICES]
    if overlap != ['BCL2', 'PIK3CG', 'PIK3CD', 'RASGRP1', 'PRKCG']:
        raise ValueError('Exact five supplemental zero-RNA candidates required')
    return {'schema': 'shared_stock_reference_metadata_v2', 'source_sha256': FIXED[SOURCE],
        'birth_registry_sha256': FIXED[REGISTRY], 'MANE_ledger_sha256': FIXED[MANE],
        'reference_contract_sha256': REFERENCE_CONTRACT_SHA256, 'reference_contracts': refs,
        'owners': owners, 'source_proof': proof, 'zero_RNA_overlap_genes': overlap,
        'old80_source_contract_sha256': old['contract_sha256'],
        'event_order': {**order, 'first80_names': old['event_order'],
            'additional82_columns': ['name', 'reaction', 'product'],
            'additional82_rows': [[event['name'], event['reaction'], event['product']] for event in extended[80:]]},
        'functional_stock_identity_validated': False,
        'scope': 'Reference encoding and event-specific chemical bodies only. No stock-origin fractions, interactions, loss/recycling, maturation, physical isoform, rate evaluation or model assignment.'}


def private_inventory():
    if PRIVATE.is_symlink():
        raise ValueError('Private prefix alias forbidden')
    if not PRIVATE.exists():
        return {}, 0, 0
    stat = PRIVATE.stat()
    if (not PRIVATE.is_dir() or PRIVATE.resolve() != PRIVATE or stat.st_uid != os.getuid()
            or stat.st_mode & 0o777 != 0o700):
        raise ValueError('Owned canonical private700 required')
    entries = {}; logical, allocated = stat.st_size, stat.st_blocks*512
    for path in PRIVATE.iterdir():
        s = path.lstat()
        if (path.name != 'batch.gb' or path.is_symlink() or not path.is_file() or s.st_uid != os.getuid()
                or s.st_nlink != 1 or s.st_mode & 0o777 != 0o600 or s.st_size > BODY_LIMIT+1):
            raise ValueError('One bounded exclusive regular600 raw batch required')
        entries[path.name] = {'bytes': s.st_size, 'sha256': digest(path)}
        logical += s.st_size; allocated += s.st_blocks*512
    if max(logical, allocated) > PRIVATE_CAP:
        raise ValueError('Private logical/allocated3MiB cap')
    return entries, logical, allocated


def resources(plan, extra=0, prelaunch=False):
    authenticate(plan)
    controller = load(ROOT/'scripts/launch_shared_stock_encoding_v2.py', 'shared_encoding_budget_only')
    own = sum((ROOT/name).stat().st_size for name in plan['phase_files'] if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    free = shutil.disk_usage(ROOT).free-extra
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    _, logical, allocated = private_inventory()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak > LIMITS['RSS_bytes']:
        raise ValueError('Worker RSS cap')
    forecast = controller.budget_forecast(read(ROOT/POLICY), code=own, project=project,
        free=free, memory=memory, private=max(logical, allocated), prelaunch=prelaunch)
    return {'code_bytes': own, 'project_bytes': project, 'root_free_bytes': free,
        'MemAvailable_bytes': memory, 'private_logical_bytes': logical, 'private_allocated_bytes': allocated,
        'self_peak_RSS_bytes': peak, **forecast}


def authenticate_approvals(plan, protocol, expected):
    authenticate(plan)
    if digest(protocol) != expected:
        raise ValueError('Frozen shared-reference profile changed')
    for name, checksum in plan['approval_sha256'].items():
        if digest(ROOT/name) != checksum or read(ROOT/name).get('passed') is not True:
            raise ValueError('Passed exact source root/peer approval required')


def write_project(path, value, plan):
    payload = body(value)
    if (str(path.relative_to(ROOT)) not in plan['phase_files']
            or len(payload) > plan['project_output_caps'][path.name]
            or sum((ROOT/name).stat().st_size for name in plan['phase_files'] if (ROOT/name).is_file())+len(payload)
                > plan['maximum_code_bytes']):
        raise ValueError('Complete source-phase or output cap; raw batch retained')
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def validate_body(payload, references):
    return coding_tools().validate_batch(payload.decode('utf-8'), references)


def compact_batch(batch, references):
    """Keep CDS-specific evidence; the complete count contract appears once."""
    refs = {reference['RNA_accession']: reference for reference in references}
    records = {}
    for accession, record in batch['records'].items():
        compact = dict(record); reference = refs[accession]
        if 'facts' in compact:
            compact['facts'] = {key: value for key, value in compact['facts'].items() if key not in reference}
        compact['reference_contract_sha256'] = contract_digest(reference)
        records[accession] = compact
    return {**batch, 'records': records}


def run(protocol, expected):
    plan = read(protocol); require_plan(plan)
    authenticate_approvals(plan, protocol, expected); before = resources(plan, prelaunch=True)
    output = ROOT/RUN_DIRECTORY
    if any(path.exists() or path.is_symlink() for path in (output, PRIVATE)):
        raise ValueError('Fresh once-only source output/private paths required')
    if PRIVATE.parent.resolve() != PRIVATE.parent or PRIVATE.parent.stat().st_uid != os.getuid():
        raise ValueError('Owned canonical private parent required')
    metadata = contracts()
    if contract_digest(metadata) != plan['metadata_contract_sha256']:
        raise ValueError('Authorized static selection/proof/count metadata differs')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    output.mkdir(); PRIVATE.mkdir(mode=0o700)
    manifest = {'protocol_sha256': expected, 'input_sha256': plan['input_sha256'],
        'approval_sha256': plan['approval_sha256'], 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'source_contract': plan['source_contract'], 'resources_before': before,
        'functional_stock_identity_validated': False}
    write_project(output/'manifest.json', manifest, plan)
    started = time.monotonic(); http = {}; batch = None; failure = None; attempts = 0
    try:
        request = urllib.request.Request(URL, headers={'Accept-Encoding': 'identity',
            'User-Agent': 'vhcell-shared-reference-encoding/1.0'}, method='GET')
        with os.fdopen(os.open(PRIVATE/'batch.gb', os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'wb') as sink:
            attempts += 1
            try:
                response = urllib.request.build_opener(transport_tools().NoRedirect()).open(request, timeout=30)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                payload, http = read_response(response, sink)
            sink.flush(); os.fsync(sink.fileno())
        # Authenticate the persisted raw byte stream BEFORE any record parsing.
        raw_files, _, _ = private_inventory()
        if (raw_files['batch.gb']['bytes'] != http['body_bytes']
                or raw_files['batch.gb']['sha256'] != http['body_sha256']):
            raise ValueError('Raw response and preserved byte hashes differ')
        require_http(http)
        evaluated = validate_body(payload, metadata['reference_contracts'])
        batch = compact_batch(evaluated, metadata['reference_contracts'])
        if batch['passed'] is not True:
            raise ValueError('At least one exact ordinary reference encoding failed; no partial promotion')
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
    all_pins_unchanged_after = False
    try:
        authenticate_approvals(plan, protocol, expected); after = resources(plan)
        if time.monotonic()-started > LIMITS['child_wall_seconds']:
            raise ValueError('Worker wall budget exceeded')
        all_pins_unchanged_after = True
    except Exception as error:
        after = {'guard_error': type(error).__name__+': '+str(error)}
        failure = failure or {'type': type(error).__name__, 'message': str(error)}
    raw_file_matches_after = None
    try:
        entries, logical, allocated = private_inventory()
        inventory = {'path': str(PRIVATE), 'inventory': entries, 'logical_bytes': logical, 'allocated_bytes': allocated}
    except Exception as error:
        inventory = {'path': str(PRIVATE), 'inventory_verified': False,
            'inventory_error': type(error).__name__+': '+str(error)}
        failure = failure or {'type': type(error).__name__, 'message': str(error)}
    if http.get('body_sha256') is not None and inventory.get('inventory') is not None:
        record = inventory['inventory'].get('batch.gb', {})
        raw_file_matches_after = record.get('sha256') == http['body_sha256'] and record.get('bytes') == http['body_bytes']
        if not raw_file_matches_after:
            failure = failure or {'type': 'ValueError', 'message': 'Preserved raw response changed after record parsing'}
    result = {'schema': 'shared_stock_encoding_result_v2', 'passed': failure is None, 'failure': failure,
        'protocol_sha256': expected, 'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'metadata_contract_sha256': plan['metadata_contract_sha256'], 'metadata': metadata,
        'HTTP': http, 'HTTP_attempts': attempts, 'batch': batch, 'private_journal': inventory,
        'resources_before': before, 'resources_after': after, 'elapsed_seconds': time.monotonic()-started,
        'all_input_pins_unchanged_after': all_pins_unchanged_after,
        'raw_response_file_hash_matches_after': raw_file_matches_after,
        'source_cell_isoform_assigned': False, 'functional_stock_identity_validated': False,
        'aggregate_stock_composition_assigned': False, 'old40_selector_modified': False,
        'model_or_rate_or_LP_calls': 0, 'redirects_followed': 0, 'automatic_retries': 0,
        'publisher_checksum_available': False,
        'hash_basis': 'Our exact versioned RefSeq response bytes, validated against retained same-row MANE sequence/count contracts. No publisher checksum, physical cell isoform or functional-stock join claim.'}
    # Preserve a bounded false receipt without repeating a failing live floor.
    write_project(output/'summary.json', result, plan)
    print(json.dumps({'passed': result['passed'], 'summary_sha256': digest(output/'summary.json')}))
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    args = parser.parse_args(); raise SystemExit(run(args.run, args.sha256))
