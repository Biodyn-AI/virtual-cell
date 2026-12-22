#!/usr/bin/env python3
"""Continue only22 missing axes, retaining the independently accepted138 pairs.

The parent constructs no native model. Three fresh children rebuild the same
REGP operator and solve fixed, disjoint missing-axis lists. Existing artifacts
are read only; operators and completed axes are never copied or recomputed.
"""
import argparse
from functools import lru_cache
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
PHASE = 'cytoplasmic_resources_v3'
RUN_DIRECTORY = 'runs/'+PHASE
PRIVATE = Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-v3')
OLD_PRIVATE = Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-v2')
JOURNAL_CAP = 8388608
GROUP_CAPS = {'endpoints': 7340032, 'batches': 524288}
POLICY = 'results/resource_budget_phase_v46.json'
OLD_WORKER = 'scripts/run_cytoplasmic_resources_v2.py'
OLD_PLAN = 'models/cytoplasmic_resources_v2.json'
OLD_SUMMARY = 'runs/cytoplasmic_resources_v2/summary.json'
OLD_EXIT = 'runs/cytoplasmic_resources_v2_exit.json'
OLD_CLOSURE = 'results/cytoplasmic_resources_preservation_v2.json'
ELIGIBILITY = 'results/cytoplasmic_resources_partial_review_v2.json'
CONTEXTS = ['Human2_Ham_QC', 'MCF10A_REGP']
APPROVALS = ('results/cytoplasmic_resources_root_review_v3.json',
    'results/cytoplasmic_resources_prelaunch_review_v3.json')
LIMITS = {'CPU_seconds': 1200, 'child_wall_seconds': 1500, 'whole_wall_seconds': 1530,
    'RSS_bytes': 4294967296, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
BATCH_LIMITS = {'CPU_seconds': 300, 'wall_seconds': 360, 'kill_grace_seconds': 5,
    'log_bytes': 16384, 'worker_receipt_bytes': 16384, 'supervisor_receipt_bytes': 16384}
FIXED_PINS = {
    POLICY: 'eb8d38a4ccb2ff48bac7913682957c71570c5387af8d0c0e3825c8686f8eea5c',
    OLD_WORKER: '04223e6eeafde55107ba8b81d1fd5376ae41a02641367e6c1c223292d36eb036',
    OLD_PLAN: '7e7279c8c64ce5c798b6960e8c0659854755038e9442a653d0f002954eb1842d',
    OLD_SUMMARY: 'd3576f006d2ff469e0347a6c2d0759afe4042d25ec32f49f5a80c4f88b3ed866',
    OLD_EXIT: 'f0cba76094c346f84a4615d625ecf3aad36200d3f6c79326d78f63719f4316d4',
    ELIGIBILITY: 'b267c2f6f6ccdfe12a145415269f20057f235cff48bc0018abfd713182ea5d72',
    OLD_CLOSURE: 'f8a8abb9efafe5d384ce6f92cdacc90ec25a045202809798fef0c7647984509c',
    'runs/cytoplasmic_resources_v2/manifest.json': '448d192e8d0fe4bd0236f9e91031a3782a85d3fb46ad0950b09a9398dc9964ad',
    'runs/cytoplasmic_resources_v2_launch.json': '0260e169e0ad2e826d201e8033a43226358db53fb9ab5dfeeb980e04dd3bb509',
}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def previous():
    if digest(ROOT/OLD_WORKER) != FIXED_PINS[OLD_WORKER]:
        raise ValueError('Immutable failed V2 worker changed')
    return load(ROOT/OLD_WORKER, 'immutable_cytoplasmic_resources_v2')


INPUTS = tuple(dict.fromkeys((*previous().INPUTS, *FIXED_PINS, OLD_CLOSURE, ELIGIBILITY,
    'scripts/run_cytoplasmic_resources_v3.py', 'tests/test_cytoplasmic_resources_v3.py',
    'docs/CYTOPLASMIC_RESOURCES_V3_PLAN.md', 'scripts/launch_cytoplasmic_resources_v3.py',
    'tests/test_cytoplasmic_resources_launcher_v3.py', 'code_history/review_cytoplasmic_resources_root_v3.py')))


def encoded(value):
    return previous().encoded(value)


def inventory_digest(inventory):
    canonical = (json.dumps(inventory, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return hashlib.sha256(canonical).hexdigest()


def contracts():
    return previous().contracts()


def batches():
    return [{'context': 'MCF10A_REGP', 'offset': start, 'axes': list(range(start, stop))}
        for start, stop in [(58, 64), (64, 72), (72, 80)]]


def validate_batch(context, offset):
    if context != 'MCF10A_REGP' or type(offset) is not int or offset not in (58, 64, 72):
        raise ValueError('One of the three fixed missing-axis batches required')
    return next(b['axes'] for b in batches() if b['offset'] == offset)


def profile_contract():
    old = previous().profile_contract()
    return {**old, 'schema': PHASE, 'run_directory': RUN_DIRECTORY, 'limits': dict(LIMITS),
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': JOURNAL_CAP},
        'maximum_code_bytes': 524288, 'project_output_caps': {'manifest.json': 16384, 'summary.json': 196608},
        'batch_limits': dict(BATCH_LIMITS), 'fixed_batches': batches(),
        'execution': 'Reuse138 independently eligible old pairs; three fixed fresh children solve only REGP58..79. No retry, operator copy, duplicate LP, fork or native free.',
        'journal_contract': {'group_caps': dict(GROUP_CAPS), 'new_endpoint_vectors': 44,
            'existing_endpoint_pairs_reused': 138, 'existing_inventory_files': 475,
            'common_operator_records_copied': 0, 'batch_logs': 3,
            'batch_worker_receipts': 3, 'batch_supervisor_receipts': 3,
            'duplicate_endpoint_basis': False},
        'reuse_contract': {'original_profile': OLD_PLAN, 'original_summary': OLD_SUMMARY,
            'original_exit': OLD_EXIT, 'original_closure': OLD_CLOSURE,
            'independent_eligibility': ELIGIBILITY, 'original_private_path': str(OLD_PRIVATE),
            'eligible_existing_axes': {'Human2_Ham_QC': list(range(80)), 'MCF10A_REGP': list(range(58))},
            'missing_axes': {'Human2_Ham_QC': [], 'MCF10A_REGP': list(range(58, 80))},
            'axis57': 'Raw NPY pair independently primal-checked; capacity reconstructed from achieved task flux, no original JSON/LP status/objective or optimality claim.',
            'original_run_passed': False}}


def require_plan(plan, frozen=True):
    if (any(plan.get(k) != v for k, v in profile_contract().items())
            or set(plan.get('input_sha256', {})) != set(INPUTS)
            or plan.get('status') not in ('DRAFT', 'FROZEN')
            or not isinstance(plan.get('phase_files'), list)
            or len(plan['phase_files']) != len(set(plan['phase_files']))
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json', RUN_DIRECTORY+'/summary.json'} <= set(plan['phase_files'])):
        raise ValueError('Exact V3 continuation contract and complete inventory required')
    if frozen and (plan['status'] != 'FROZEN' or set(plan.get('approval_sha256', {})) != set(APPROVALS)):
        raise ValueError('Frozen V3 root and peer approvals required')


def validate_eligibility(receipt, inventory, protocol_sha, summary_sha, exit_sha, operator_hashes):
    expected_existing = {'Human2_Ham_QC': list(range(80)), 'MCF10A_REGP': list(range(58))}
    expected_missing = {'Human2_Ham_QC': [], 'MCF10A_REGP': list(range(58, 80))}
    expected_batches = {'Human2_Ham_QC': list(range(0, 80, 8)), 'MCF10A_REGP': list(range(0, 56, 8))}
    incomplete = {'context': 'MCF10A_REGP', 'offset': 56, 'worker_receipt_absent': True,
        'returned_axes': [56], 'batch_passed': False}
    if (receipt.get('schema') != 'cytoplasmic_resources_partial_review_v2'
            or any(receipt.get(k) is not True for k in ('passed', 'partial_preservation_passed'))
            or receipt.get('all_pins_and_private_files_unchanged_before_after') is not True
            or any(receipt.get(k) is not False for k in ('resource_feasibility_passed', 'original_run_passed'))
            or receipt.get('protocol_sha256') != protocol_sha or receipt.get('summary_sha256') != summary_sha
            or receipt.get('exit_sha256') != exit_sha or len(inventory) != 475
            or receipt.get('private_inventory_sha256') != inventory_digest(inventory)
            or receipt.get('operator_hashes') != operator_hashes
            or receipt.get('eligible_existing_axes') != expected_existing
            or receipt.get('missing_axes') != expected_missing
            or receipt.get('completed_batch_offsets') != expected_batches
            or receipt.get('incomplete_batch') != incomplete
            or receipt.get('acknowledged_endpoint_pairs') != 137
            or receipt.get('returned_endpoint_vectors') != 276
            or receipt.get('eligible_endpoint_pairs') != 138
            or receipt.get('unacknowledged_axis57', {}).get('eligible') is not True):
        raise ValueError('Exact passed partial eligibility for138 pairs; original V2 remains failed')


def authenticate(plan):
    """Project metadata only; preparers do not activate the old private intake."""
    if any(plan['input_sha256'].get(name) != checksum for name, checksum in FIXED_PINS.items()):
        raise ValueError('Fixed continuation source/history/budget pin changed')
    for name, checksum in plan['input_sha256'].items():
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != checksum:
            raise ValueError('Direct continuation input changed: '+name)
    old_plan = read(ROOT/OLD_PLAN); previous().authenticate(old_plan)
    summary, exit_receipt = read(ROOT/OLD_SUMMARY), read(ROOT/OLD_EXIT)
    review = read(ROOT/ELIGIBILITY); closure = read(ROOT/OLD_CLOSURE)
    if (old_plan.get('status') != 'FROZEN' or summary.get('passed') is not False
            or exit_receipt.get('passed') is not False or summary.get('protocol_sha256') != FIXED_PINS[OLD_PLAN]
            or exit_receipt.get('protocol_sha256') != FIXED_PINS[OLD_PLAN]
            or summary['private_journal'].get('path') != str(OLD_PRIVATE)
            or summary.get('original_snapshot_domain_passed') is not False
            or closure.get('preservation_passed') is not True
            or closure.get('resource_feasibility_passed') is not False):
        raise ValueError('Preserved failed V2 and passed independent partial review required')
    validate_eligibility(review, summary['private_journal']['inventory'], FIXED_PINS[OLD_PLAN],
        FIXED_PINS[OLD_SUMMARY], FIXED_PINS[OLD_EXIT], review['operator_hashes'])
    for name, size, checksum in closure['entries']:
        if (ROOT/name).stat().st_size != size or digest(ROOT/name) != checksum:
            raise ValueError('Closed failed V2 artifact changed: '+name)


def authenticate_old_private():
    """Read only after the frozen continuation authorizes eligible-artifact reuse."""
    summary, review = read(ROOT/OLD_SUMMARY), read(ROOT/ELIGIBILITY)
    expected = summary['private_journal']['inventory']
    if (OLD_PRIVATE.is_symlink() or OLD_PRIVATE.resolve() != OLD_PRIVATE
            or not OLD_PRIVATE.is_dir()):
        raise ValueError('Original canonical V2 private root required')
    observed = previous().journal_inventory(OLD_PRIVATE)
    if observed != expected:
        raise ValueError('Every one of475 original private artifacts must remain unchanged')
    hashes = {context: read(OLD_PRIVATE/'operators'/f'{context}.json')['hashes'] for context in CONTEXTS}
    validate_eligibility(review, expected, FIXED_PINS[OLD_PLAN], FIXED_PINS[OLD_SUMMARY], FIXED_PINS[OLD_EXIT], hashes)
    return {'inventory_sha256': inventory_digest(observed), 'operator_hashes': hashes}


def intake(plan):
    authenticate(plan); binding = authenticate_old_private()
    summary = read(ROOT/OLD_SUMMARY)
    path = OLD_PRIVATE/'endpoints'/'derived_demands_mol_s.npy'
    if digest(path) != summary['derived_demand_sha256']:
        raise ValueError('Unchanged old derived-demand file required')
    demands = np.load(path, allow_pickle=False)
    if (demands.shape != (6, 10, 80) or demands.dtype != np.dtype('<f8')
            or not np.isfinite(demands).all() or np.any(demands < 0)
            or hashlib.sha256(demands.tobytes(order='C')).hexdigest()
                != '7b8b68e7d7dd38a4bd350ccb88ecf87b07bcfbf1126f4e639e472b29fa498900'):
        raise ValueError('Exact accepted ERBB4-only80 request grid required')
    return {'references': contracts()['references'], 'derived_rates': demands,
        'derived_demand_sha256': summary['derived_demand_sha256'],
        'derived_rate_SHA256_by_case': summary['derived_rate_SHA256_by_case'],
        'derivation': summary['derivation'], 'reuse_binding': binding}


def create_journal(prefix):
    prefix = Path(prefix)
    if prefix.parent.resolve() != prefix.parent or prefix.parent.stat().st_uid != os.getuid():
        raise ValueError('Owned canonical parent required')
    prefix.mkdir(mode=0o700)
    for group in GROUP_CAPS:
        (prefix/group).mkdir(mode=0o700)


def allowed_files(group):
    if group == 'endpoints':
        return {f'MCF10A_REGP_{i}{suffix}' for i in range(58, 80) for suffix in ('.json', '_zero.npy', '_peak.npy')}
    if group == 'batches':
        return {f'MCF10A_REGP_{start}{suffix}' for start in (58, 64, 72)
            for suffix in ('.log', '_worker.json', '_supervisor.json')}
    raise ValueError('Fixed continuation subjournal required')


def _journal_scan(prefix, hash_files):
    prefix = Path(prefix)
    if prefix.is_symlink():
        raise ValueError('Aliased continuation journal')
    if not prefix.exists():
        return {}, 0
    root_stat = prefix.stat()
    if (not prefix.is_dir() or prefix.resolve() != prefix or root_stat.st_uid != os.getuid()
            or root_stat.st_mode & 0o777 != 0o700):
        raise ValueError('Owned canonical private700 required')
    entries = {}; logical, allocated = root_stat.st_size, root_stat.st_blocks*512
    if set(p.name for p in prefix.iterdir()) != set(GROUP_CAPS):
        raise ValueError('Only endpoints and batches; no copied operators')
    for group, cap in GROUP_CAPS.items():
        directory = prefix/group; s = directory.lstat()
        if (directory.is_symlink() or not directory.is_dir() or s.st_uid != os.getuid()
                or s.st_mode & 0o777 != 0o700):
            raise ValueError('Owned subjournal700 required')
        group_logical, group_allocated = s.st_size, s.st_blocks*512
        for path in directory.iterdir():
            stat = path.lstat()
            if (path.name not in allowed_files(group) or path.is_symlink() or not path.is_file()
                    or stat.st_uid != os.getuid() or stat.st_nlink != 1 or stat.st_mode & 0o777 != 0o600):
                raise ValueError('Only registered new-axis owned600 artifacts permitted')
            record = {'bytes': stat.st_size, 'allocated_bytes': stat.st_blocks*512}
            if hash_files:
                record['sha256'] = digest(path)
            entries[str(path.relative_to(prefix))] = record
            group_logical += stat.st_size; group_allocated += stat.st_blocks*512
        if max(group_logical, group_allocated) > cap:
            raise ValueError('Continuation subjournal cap')
        logical += group_logical; allocated += group_allocated
    if max(logical, allocated) > JOURNAL_CAP:
        raise ValueError('Continuation logical/allocated8MiB cap')
    return entries, max(logical, allocated)


def journal_inventory(prefix):
    return _journal_scan(prefix, True)[0]


def journal_stat_usage(prefix):
    """Bounded metadata-only scan: never hash old or new arrays in a live probe."""
    return _journal_scan(prefix, False)[1]


def journal_usage(prefix):
    return journal_stat_usage(prefix)


def write_private_json(prefix, relative, value, maximum):
    prefix = Path(prefix); payload = encoded(value)
    if len(payload) > maximum or relative not in {f'batches/{name}' for name in allowed_files('batches')}:
        raise ValueError('Registered bounded batch JSON required')
    block = os.statvfs(prefix).f_frsize
    if journal_stat_usage(prefix)+((len(payload)+block-1)//block)*block+block > JOURNAL_CAP:
        raise ValueError('New private return would exceed8MiB')
    with os.fdopen(os.open(prefix/relative, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    journal_inventory(prefix)


def save_endpoint(prefix, context, index, endpoint):
    if context != 'MCF10A_REGP' or type(index) is not int or index not in range(58, 80):
        raise ValueError('Only one registered missing owner may be preserved')
    # Reserve the exposed vectors and a conservative uncompressed JSON bound
    # before delegating unchanged persistence. Assessment happens afterwards.
    upper = 65536+len(encoded({k: v for k, v in endpoint.items() if not k.startswith('_')}))
    upper += sum(np.asarray(endpoint[key]).nbytes+256 for key in ('_zero_fluxes', '_capacity_fluxes') if key in endpoint)
    if journal_stat_usage(prefix)+upper > JOURNAL_CAP:
        raise ValueError('Full exposed endpoint cannot fit remaining private allowance')
    previous().previous().save_endpoint(Path(prefix)/'endpoints', context, index, endpoint)
    journal_inventory(prefix)


def compare_operator(matrix, bounds, metadata, old):
    """Require full numeric equality, beyond hashes and dimensions alone."""
    observed = previous().operator_metadata(matrix, bounds, metadata['reaction_ids'],
        metadata['metabolite_ids'], metadata['audits'])
    old_observed = previous().operator_metadata(old['matrix'], old['bounds'],
        old['metadata']['reaction_ids'], old['metadata']['metabolite_ids'], old['metadata']['audits'])
    if (observed != metadata or old_observed != old['metadata'] or metadata != old['metadata']
            or not np.array_equal(np.asarray(bounds).view(np.uint64), old['bounds'].view(np.uint64))):
        raise ValueError('Rebuilt common operator/order/bounds/audits differs from accepted V2')
    a, b = matrix.tocsr(copy=True), old['matrix'].tocsr(copy=True)
    a.sort_indices(); b.sort_indices()
    if (a.shape != b.shape or not np.array_equal(a.indptr, b.indptr)
            or not np.array_equal(a.indices, b.indices)
            or not np.array_equal(a.data.view(np.uint64), b.data.view(np.uint64))):
        raise ValueError('Rebuilt full CSR arrays differ from accepted V2')


def recovered_record(recovered, audit):
    """Build RAM-only metadata for the independently checked unacknowledged pair.

    This is an achieved primal endpoint, not an invented original solver report.
    No old endpoint JSON is generated or written.
    """
    if (not isinstance(recovered, dict) or recovered.get('eligible') is not True
            or recovered.get('context') != 'MCF10A_REGP' or recovered.get('axis') != 57
            or recovered.get('original_endpoint_JSON_absent') is not True
            or any(recovered.get(k) is not False for k in ('original_LP_status_available',
                'original_objective_scale_available', 'optimality_claimed'))
            or recovered.get('task_reaction') != audit['translation_reaction']
            or recovered.get('delivery_reaction') != audit['delivery_reaction']
            or type(recovered.get('capacity_from_peak_task_flux')) not in (int, float)
            or not np.isfinite(recovered['capacity_from_peak_task_flux'])
            or recovered['capacity_from_peak_task_flux'] <= 0
            or set(recovered.get('file_sha256', {})) != {'MCF10A_REGP_57_zero.npy', 'MCF10A_REGP_57_peak.npy'}):
        raise ValueError('Exact independently eligible axis57 primal recovery required')
    endpoint = {'capacity': recovered['capacity_from_peak_task_flux'],
        'certificate_status': 'numerical_endpoint_certificate',
        'translation_reaction': audit['translation_reaction'], 'delivery_reaction': audit['delivery_reaction'],
        'original_LP_status_available': False, 'original_objective_scale_available': False,
        'optimality_claimed': False, 'original_endpoint_JSON_absent': True,
        'capacity_source': 'Independently reconstructed achieved task flux; no original solver status.'}
    return {'endpoint': endpoint, 'observed_arrays': {kind: {'sha256': recovered['file_sha256'][f'MCF10A_REGP_57_{kind}.npy']}
        for kind in ('zero', 'peak')}}


def reconstruct_endpoints(old_prefix, new_prefix, context, operator, recovery=None):
    endpoints = []
    for index in range(80):
        prefix = Path(new_prefix) if context == 'MCF10A_REGP' and index >= 58 else Path(old_prefix)
        name = f'{context}_{index}'; audit = operator['metadata']['audits'][index]
        record = recovered_record(recovery, audit) if context == 'MCF10A_REGP' and index == 57 else read(prefix/'endpoints'/(name+'.json'))
        endpoint = dict(record['endpoint'])
        if any(endpoint.get(k) != audit[k] for k in ('translation_reaction', 'delivery_reaction')):
            raise ValueError('Returned endpoint owner differs from common source audit')
        for kind, key in [('zero', '_zero_fluxes'), ('peak', '_capacity_fluxes')]:
            path = prefix/'endpoints'/(name+'_'+kind+'.npy')
            if digest(path) != record['observed_arrays'][kind]['sha256']:
                raise ValueError('Returned old/new endpoint array changed')
            endpoint[key] = np.load(path, allow_pickle=False)
        if context == 'MCF10A_REGP' and index == 57:
            if (prefix/'endpoints'/(name+'.json')).exists():
                raise ValueError('The unavailable original57 JSON must remain absent')
            task = operator['metadata']['reaction_ids'].index(audit['translation_reaction'])
            if float(endpoint['_capacity_fluxes'][task]) != endpoint['capacity']:
                raise ValueError('Recovered57 capacity must equal its exact saved achieved task flux')
        previous().previous().validate_endpoint(endpoint, len(operator['metadata']['reaction_ids']))
        endpoint['_reaction_ids'] = operator['metadata']['reaction_ids']
        endpoint['_stoichiometry'] = operator['matrix']; endpoints.append(endpoint)
    return endpoints


def batch_command(protocol, expected, context, offset):
    validate_batch(context, offset)
    return [str(ROOT/'.venv/bin/python'), '-B', str(ROOT/'scripts/run_python.py'), '-B',
        str(ROOT/'scripts/run_cytoplasmic_resources_v3.py'), '--run', str(protocol), '--sha256', expected,
        '--axis-batch', context, '--offset', str(offset)]


def validate_batch_result(record, expected, context, offset, operator_hashes):
    axes = validate_batch(context, offset)
    if (record.get('passed') is not True or record.get('protocol_sha256') != expected
            or record.get('context') != context or record.get('offset') != offset
            or record.get('completed_axes') != axes or record.get('all_pins_unchanged_after') is not True
            or record.get('operator_hashes') != operator_hashes):
        raise ValueError('Exact new-axis child receipt and unchanged common operator required')


def require_fresh_batch(prefix, context, offset):
    for index in validate_batch(context, offset):
        for suffix in ('.json', '_zero.npy', '_peak.npy'):
            path = Path(prefix)/'endpoints'/f'{context}_{index}{suffix}'
            if path.exists() or path.is_symlink():
                raise FileExistsError('An exposed endpoint blocks repeated LP construction')


def cpu_seconds():
    own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime


def own_RSS():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')


def live_floors(reservation):
    """No hashes or project walk: conservative pre-boundary reservation only."""
    private = journal_stat_usage(PRIVATE)
    free = shutil.disk_usage(ROOT).free
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    policy = reservation['policy']
    # Other registered fresh caches receive no live credit here. Their bytes
    # are outside this process's ownership and need no inspection.
    other_private = sum(policy['new_private_caches'].values())-JOURNAL_CAP
    if (memory < LIMITS['live_MemAvailable_bytes']
            or free-reservation['reserved_project_bytes']-(JOURNAL_CAP-private)-other_private
                < policy['minimum_filesystem_free_bytes']):
        raise ValueError('Live memory/filesystem floor')


def live_probe(reservation):
    last = [None]
    def probe():
        if cpu_seconds() > LIMITS['CPU_seconds'] or own_RSS() > LIMITS['RSS_bytes']:
            raise ValueError('Fast worker cumulative CPU/RSS guard')
        now = time.monotonic()
        if last[0] is None or now-last[0] >= 1.:
            live_floors(reservation); last[0] = now
    return probe


def resources(plan, extra=0, prelaunch=False):
    controller = load(ROOT/'scripts/launch_cytoplasmic_resources_v3.py', 'continuation_budget_only')
    policy = read(ROOT/POLICY)
    code = sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    private = journal_stat_usage(PRIVATE)
    forecast = controller.budget_forecast(policy, code=code+extra, project=project+extra,
        free=free-extra, memory=memory, private=private, prelaunch=prelaunch)
    return {'code_bytes': code+extra, 'project_bytes': project+extra, 'root_free_bytes': free-extra,
        'MemAvailable_bytes': memory, 'private_bytes': private, 'reaped_family_CPU_seconds': cpu_seconds(), **forecast}


def guard(plan, protocol, expected, prelaunch=False):
    """Full pin/inventory/project checks only at registered work boundaries."""
    authenticate(plan)
    if digest(protocol) != expected:
        raise ValueError('Frozen V3 protocol changed')
    for name, checksum in plan['approval_sha256'].items():
        if digest(ROOT/name) != checksum or read(ROOT/name).get('passed') is not True:
            raise ValueError('Passed V3 approval changed')
    if cpu_seconds() > LIMITS['CPU_seconds'] or own_RSS() > LIMITS['RSS_bytes']:
        raise ValueError('Worker cumulative CPU/RSS cap')
    authenticate_old_private(); journal_inventory(PRIVATE)
    return resources(plan, prelaunch=prelaunch)


def reservation(snapshot):
    return {'reserved_project_bytes': snapshot['remaining_project_bytes'], 'policy': read(ROOT/POLICY)}


def write_project(path, value, plan):
    payload = encoded(value)
    if (str(path.relative_to(ROOT)) not in plan['phase_files']
            or len(payload) > plan['project_output_caps'][path.name]
            or sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())+len(payload)
                > plan['maximum_code_bytes']):
        raise ValueError('Complete V3/project-output cap; private returns preserved')
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def supervise_batch(watchdog, prefix, command, context, offset, probe):
    validate_batch(context, offset); os.umask(0o077)
    name = f'{context}_{offset}'; log = Path(prefix)/'batches'/(name+'.log')
    try:
        result = watchdog.supervised(command, log, wall_seconds=360, grace_seconds=5,
            probe=probe, log_cap=BATCH_LIMITS['log_bytes'])
    except Exception as error:
        result = {'passed': False, 'supervisor_error': type(error).__name__+': '+str(error),
            'owned_descendants_remaining_at_exit': watchdog.owned_descendants()}
    result.update(command=command, context=context, offset=offset)
    write_private_json(prefix, 'batches/'+name+'_supervisor.json', result, BATCH_LIMITS['supervisor_receipt_bytes'])
    return result


def run_batch(protocol, expected, context, offset):
    axes = validate_batch(context, offset); plan = read(protocol); require_plan(plan)
    guard(plan, protocol, expected)
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    name = f'{context}_{offset}'; receipt = PRIVATE/'batches'/(name+'_worker.json')
    if receipt.exists() or receipt.is_symlink():
        raise FileExistsError('No batch retry/overwrite')
    require_fresh_batch(PRIVATE, context, offset)
    manifest = read(ROOT/RUN_DIRECTORY/'manifest.json')
    if manifest['protocol_sha256'] != expected or manifest['input_sha256'] != plan['input_sha256']:
        raise ValueError('Preserved continuation intake required before native construction')
    earlier = {64: 58, 72: 64}
    if offset in earlier:
        prior = read(PRIVATE/'batches'/f'{context}_{earlier[offset]}_worker.json')
        old_hashes = read(OLD_PRIVATE/'operators'/f'{context}.json')['hashes']
        validate_batch_result(prior, expected, context, earlier[offset], old_hashes)
    started = time.monotonic()
    result = {'passed': False, 'failure': None, 'protocol_sha256': expected,
        'context': context, 'offset': offset, 'completed_axes': []}
    try:
        refs = contracts()['references']
        # The only production model/solver construction branch in this file.
        from cobra.util.array import create_stoichiometric_matrix
        from vhcell.biosynthesis import capacity_endpoints
        from vhcell.task_assembly_v2 import assemble_reference_tasks
        loader = load(ROOT/'scripts/run_pten_coupling.py', 'continuation_native_loader')
        models, medium = loader.load_models()
        native = models.pop(context); del models, medium; gc.collect()
        union, audits = assemble_reference_tasks(native, refs)
        if union is not native:
            raise ValueError('Assembler must own exactly one native model')
        ids = [reaction.id for reaction in union.reactions]
        matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr(); matrix.sort_indices()
        bounds = np.asarray([reaction.bounds for reaction in union.reactions], dtype='<f8')
        metadata = previous().operator_metadata(matrix, bounds, ids, [m.id for m in union.metabolites], audits)
        old_operator = previous().load_operator(OLD_PRIVATE, context)
        compare_operator(matrix, bounds, metadata, old_operator)
        result['operator_hashes'] = metadata['hashes']; del old_operator
        for index in axes:
            guard(plan, protocol, expected)
            print('Missing axis', context, index, refs[index]['event'], flush=True)
            endpoint = previous().previous().pure_endpoint(union, audits, index,
                previous().previous().objective_scale(refs[index]), capacity_endpoints)
            save_endpoint(PRIVATE, context, index, endpoint)
            previous().previous().validate_endpoint(endpoint, len(ids))
            if (ids != [reaction.id for reaction in union.reactions]
                    or not np.array_equal(bounds.view(np.uint64), np.asarray([reaction.bounds for reaction in union.reactions], dtype='<f8').view(np.uint64))):
                raise ValueError('Axis selection did not restore the exact common order/bounds')
            result['completed_axes'].append(index); del endpoint; gc.collect()
            guard(plan, protocol, expected)
        result['passed'] = True
    except Exception as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
    try:
        guard(plan, protocol, expected); result['all_pins_unchanged_after'] = True
    except Exception as error:
        result.update(passed=False, final_guard_error=type(error).__name__+': '+str(error))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result.update(elapsed_seconds=time.monotonic()-started, CPU_seconds=usage.ru_utime+usage.ru_stime,
        peak_RSS_bytes=usage.ru_maxrss*1024)
    write_private_json(PRIVATE, 'batches/'+name+'_worker.json', result, BATCH_LIMITS['worker_receipt_bytes'])
    print(json.dumps({'passed': result['passed'], 'context': context, 'offset': offset,
        'receipt_sha256': digest(receipt)}), flush=True)
    return int(not result['passed'])


def run(protocol, expected):
    plan = read(protocol); require_plan(plan); before = guard(plan, protocol, expected, prelaunch=True)
    output = ROOT/RUN_DIRECTORY
    if any(path.exists() or path.is_symlink() for path in (output, PRIVATE)):
        raise ValueError('Fresh continuation output/private paths required')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (1200, 1200))
    output.mkdir(); create_journal(PRIVATE); started = time.monotonic()
    result = {'schema': 'cytoplasmic_resources_result_v3', 'passed': False, 'failure': None,
        'protocol_sha256': expected, 'contexts': {}, 'completed_batches': [],
        'original_V2_run_passed': False, 'original_snapshot_domain_passed': False,
        'existing_endpoint_pairs_reused': 138, 'new_endpoint_pairs_registered': 22,
        'parent_native_models_constructed': 0, 'continuous_biological_envelope': False,
        'new_expression_or_counter_calls': 0, 'source_cell_isoform_assigned': False,
        'experimental_validation': False, 'metabolic_feedback': False, 'exact_capacity_optimality_claimed': False}
    try:
        selected = intake(plan); refs = selected['references']; names = [ref['event'] for ref in refs]
        write_project(output/'manifest.json', {'protocol_sha256': expected,
            'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
            'contract_sha256': plan['contract_sha256'], 'resources_before': before,
            'reuse_binding': selected['reuse_binding'], 'derived_demand_sha256': selected['derived_demand_sha256'],
            'fixed_batches': batches(), 'original_V2_run_passed': False}, plan)
        result.update(derived_demand_sha256=selected['derived_demand_sha256'],
            derived_rate_SHA256_by_case=selected['derived_rate_SHA256_by_case'], derivation=selected['derivation'],
            zero_sampled_owners=[name for name, q in zip(names, selected['derived_rates'].max(axis=(0, 1))) if q == 0],
            reuse_binding=selected['reuse_binding'])
        watch = load(ROOT/'scripts/supervise_lm_payloads.py', 'continuation_owned_watchdog')
        for batch in batches():
            context, offset = batch['context'], batch['offset']
            boundary = guard(plan, protocol, expected)
            print('Starting fixed missing-axis batch', context, offset, flush=True)
            supervised = supervise_batch(watch, PRIVATE, batch_command(protocol, expected, context, offset),
                context, offset, live_probe(reservation(boundary)))
            if supervised.get('passed') is not True or supervised.get('owned_descendants_remaining_at_exit') != []:
                raise ValueError('Missing-axis batch failed/retained a child; no retry')
            child = read(PRIVATE/'batches'/f'{context}_{offset}_worker.json')
            validate_batch_result(child, expected, context, offset, selected['reuse_binding']['operator_hashes'][context])
            result['completed_batches'].append(batch); guard(plan, protocol, expected)
            print('Completed fixed missing-axis batch', context, offset, flush=True)
        # Parent numerical assembly only; no native model or optimizer call.
        from vhcell.joint_resources import prepare_joint_certificate
        converted = np.asarray([[previous().previous().requests(row) for row in case] for case in selected['derived_rates']])
        for context in CONTEXTS:
            guard(plan, protocol, expected)
            operator = previous().load_operator(OLD_PRIVATE, context)
            endpoints = reconstruct_endpoints(OLD_PRIVATE, PRIVATE, context, operator,
                read(ROOT/ELIGIBILITY)['unacknowledged_axis57'])
            certificate = prepare_joint_certificate(endpoints, operator['matrix'], operator['bounds'])
            report = previous().previous().admissions(certificate, converted, converted.max(axis=(0, 1)))
            result['contexts'][context] = {'capacities': [endpoint['capacity'] for endpoint in endpoints],
                'operator_hashes': operator['metadata']['hashes'], **report}
            if not report['passed']:
                raise ValueError('Unchanged284-witness joint primal admission failed')
            del operator, endpoints, certificate; gc.collect(); guard(plan, protocol, expected)
        result.update(passed=True, references=refs,
            cost_vectors=previous().previous().legacy().ledger(refs, np.zeros(80), names=names)['per_event'])
    except Exception as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
    try:
        result['resources_after'] = guard(plan, protocol, expected); result['all_pins_unchanged_after'] = True
    except Exception as error:
        result.update(passed=False, integrity_or_resource_failure=type(error).__name__+': '+str(error))
    try:
        result['private_journal'] = {'path': str(PRIVATE), 'inventory': journal_inventory(PRIVATE),
            'maximum_logical_or_allocated_bytes': journal_stat_usage(PRIVATE)}
    except Exception as error:
        result.update(passed=False, private_inventory_failure=type(error).__name__+': '+str(error))
    result.update(elapsed_seconds=time.monotonic()-started, reaped_family_CPU_seconds=cpu_seconds(),
        preservation_scope='All new exposed zero/peak arrays before checks; unchanged old475 files read only, no duplicate operators or basis. Internal withheld solver arrays unavailable.')
    write_project(output/'summary.json', result, plan)
    print(json.dumps({'passed': result['passed'], 'failure': result['failure'],
        'summary_sha256': digest(output/'summary.json')}), flush=True)
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    parser.add_argument('--axis-batch', choices=CONTEXTS); parser.add_argument('--offset', type=int)
    args = parser.parse_args()
    if (args.axis_batch is None) != (args.offset is None):
        parser.error('--axis-batch and --offset are required together')
    raise SystemExit(run_batch(args.run, args.sha256, args.axis_batch, args.offset)
        if args.axis_batch is not None else run(args.run, args.sha256))
