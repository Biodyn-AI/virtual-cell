#!/usr/bin/env python3
"""Fixed fresh-process batches; immutable80-owner chemistry and witness math.

The parent holds only reference metadata and numerical arrays. Native metabolic
models/solvers exist only in --axis-batch fresh Python children, whose process
exit bounds their native allocation lifetime. No fork or explicit native free.
"""
import argparse
from functools import lru_cache
import gc
import hashlib
import importlib.util
import io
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
PHASE = 'cytoplasmic_resources_v2'
RUN_DIRECTORY = 'runs/'+PHASE
PRIVATE = Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-v2')
JOURNAL_CAP = 67108864
GROUP_CAPS = {'endpoints': 33554432, 'operators': 16777216, 'batches': 4194304}
POLICY = 'results/resource_budget_phase_v42.json'
V1_WORKER = 'scripts/run_cytoplasmic_resources_v1.py'
V1_PLAN = 'models/cytoplasmic_resources_v1.json'
V1_CLOSURE = 'results/cytoplasmic_resources_preservation_v1.json'
V1_EXIT = 'runs/cytoplasmic_resources_v1_exit.json'
CONTEXTS = ['Human2_Ham_QC', 'MCF10A_REGP']
COLUMNS, ROWS = [12908, 6822], [8454, 4879]
APPROVALS = ('results/cytoplasmic_resources_root_review_v2.json',
             'results/cytoplasmic_resources_prelaunch_review_v2.json')
LIMITS = {'CPU_seconds': 3300, 'child_wall_seconds': 3540, 'whole_wall_seconds': 3600,
    'RSS_bytes': 4294967296, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
BATCH_LIMITS = {'CPU_seconds': 300, 'wall_seconds': 360, 'kill_grace_seconds': 5,
    'log_bytes': 16384, 'worker_receipt_bytes': 16384, 'supervisor_receipt_bytes': 16384}
FIXED_PINS = {
    POLICY: '14971cce66a789bde9fe16ca65eeaa33a7eb0ca7e0ac8a510c103834c5c6fac6',
    V1_WORKER: '4676bdaf29205c2e32140fcf8c01e79b0ec4aeabd8a3ceac9c4041fb4300f04e',
    V1_PLAN: 'f5fd17018d632d6e51b0e6a35f116511c88bdce952606305d70249e6a45b2393',
    V1_CLOSURE: '419034da3c6ce6d2fa0e093d486c04022f3923e06bd5a60eefc7efe1690d33dd',
    V1_EXIT: 'f16501916625073116ef8f9668a40dee8f22ed220a1ce69a175c0014ab999fa6',
    'src/vhcell/task_assembly_v2.py': '87118260d88ecb93bd8677d818d94b24e990aacdfaf3a57a366d431b561a8fc0',
    'tests/test_task_assembly_v2.py': 'e46a57699b7a3ebf7fe31cae6c5b7d4a4e4734055f1e32857b600f712c0a0bc7',
    'docs/TASK_ASSEMBLY_V2.md': '64796d34d7371e38dee1e007428a3f4c3ad81571ecff321a94dd63a57138fed2',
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
    if digest(ROOT/V1_WORKER) != FIXED_PINS[V1_WORKER]:
        raise ValueError('Immutable V1 worker changed')
    return load(ROOT/V1_WORKER, 'closed_cytoplasmic_resources_v1')


INPUTS = tuple(dict.fromkeys((*previous().INPUTS, *FIXED_PINS,
    'src/vhcell/task_assembly_v2.py', 'tests/test_task_assembly_v2.py', 'docs/TASK_ASSEMBLY_V2.md',
    'scripts/run_cytoplasmic_resources_v2.py', 'tests/test_cytoplasmic_resources_v2.py',
    'docs/CYTOPLASMIC_RESOURCES_V2_PLAN.md', 'scripts/launch_cytoplasmic_resources_v2.py',
    'tests/test_cytoplasmic_resources_launcher_v2.py', 'code_history/review_cytoplasmic_resources_root_v2.py')))


def encoded(value):
    return previous().body(value)


def contracts():
    return previous().contracts()


def batches():
    return [{'context': c, 'offset': offset} for c in CONTEXTS for offset in range(0, 80, 8)]


def validate_batch(context, offset):
    if context not in CONTEXTS or type(offset) is not int or offset not in range(0, 80, 8):
        raise ValueError('One fixed context/8-axis batch required')


def profile_contract():
    old = previous().profile_contract()
    return {**old, 'schema': PHASE, 'run_directory': RUN_DIRECTORY, 'limits': dict(LIMITS),
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': JOURNAL_CAP},
        'maximum_code_bytes': 1048576, 'project_output_caps': {'manifest.json': 32768, 'summary.json': 262144},
        'batch_limits': dict(BATCH_LIMITS), 'fixed_batches': batches(),
        'parent_native_models_constructed': 0,
        'execution': 'Twenty fixed serial fresh-Python8-axis children; no fork/native free/retry. Parent generic numerical helpers may import Cobra but construct no native model or solver.',
        'journal_contract': {'group_caps': dict(GROUP_CAPS), 'exposed_endpoint_vectors': 320,
            'common_operator_records_per_context': 3, 'batch_logs': 20, 'batch_worker_receipts': 20,
            'batch_supervisor_receipts': 20, 'duplicate_endpoint_basis': False},
        'V1_history': {'resource_feasibility_passed': False, 'summary_absent': True,
            'closure': V1_CLOSURE, 'exit': V1_EXIT}}


def require_plan(plan, frozen=True):
    if (any(plan.get(k) != v for k, v in profile_contract().items())
            or set(plan.get('input_sha256', {})) != set(INPUTS)
            or plan.get('status') not in ('DRAFT', 'FROZEN')
            or not isinstance(plan.get('phase_files'), list)
            or len(set(plan['phase_files'])) != len(plan['phase_files'])
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json', RUN_DIRECTORY+'/summary.json'} <= set(plan['phase_files'])):
        raise ValueError('Exact V2 execution/scientific contract and complete inventory required')
    if frozen and (plan['status'] != 'FROZEN' or set(plan.get('approval_sha256', {})) != set(APPROVALS)):
        raise ValueError('Frozen V2 root and peer approvals required')


def authenticate(plan):
    if any(plan['input_sha256'].get(n) != h for n, h in FIXED_PINS.items()):
        raise ValueError('Fixed V2/history pin changed')
    # Closed JSON maps are followed only after direct bytes are authenticated.
    for name, h in plan['input_sha256'].items():
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != h:
            raise ValueError('Direct V2 input changed: '+name)
    closed = read(ROOT/V1_CLOSURE)
    if closed.get('preservation_passed') is not True or closed.get('resource_feasibility_passed') is not False:
        raise ValueError('V1 must remain a closed failed resource attempt')
    for name, size, h in closed['entries']:
        if digest(ROOT/name) != h:
            raise ValueError('Closed V1 evidence changed: '+name)
    if (ROOT/'runs/cytoplasmic_resources_v1/summary.json').exists():
        raise ValueError('Do not manufacture the missing V1 summary')
    previous().authenticate(plan)


def intake(plan):
    authenticate(plan)
    return previous().intake(plan)


def journal_budget():
    # Endpoint/derived bytes retain the unchanged helper's stricter32MiB cap.
    total = sum(GROUP_CAPS.values())+4*65536
    if total > JOURNAL_CAP:
        raise ValueError('Uncompressed subjournals do not fit total64MiB')
    return {'endpoint_group_cap': GROUP_CAPS['endpoints'], 'operator_group_cap': GROUP_CAPS['operators'],
        'batch_group_cap': GROUP_CAPS['batches'], 'directory_reserve': 4*65536,
        'total_upper_bytes': total, 'endpoint_forecast': previous().journal_budget(COLUMNS)}


def create_journal(prefix):
    prefix = Path(prefix); prefix.mkdir(mode=0o700)
    for group in GROUP_CAPS:
        (prefix/group).mkdir(mode=0o700)


def journal_inventory(prefix):
    prefix = Path(prefix)
    if prefix.is_symlink():
        raise ValueError('Aliased V2 private root')
    if not prefix.exists():
        return {}
    root_stat = prefix.stat()
    if not prefix.is_dir() or root_stat.st_uid != os.getuid() or root_stat.st_mode & 0o777 != 0o700:
        raise ValueError('Owned private root700 required')
    entries = {}; logical = root_stat.st_size; allocated = root_stat.st_blocks*512
    for path in prefix.iterdir():
        if path.name not in GROUP_CAPS or path.is_symlink() or not path.is_dir():
            raise ValueError('Only fixed V2 subjournals permitted')
        s = path.stat()
        if s.st_uid != os.getuid() or s.st_mode & 0o777 != 0o700:
            raise ValueError('Owned subjournal700 required')
        group_logical, group_allocated = s.st_size, s.st_blocks*512
        for f in path.iterdir():
            st = f.lstat()
            if (f.is_symlink() or not f.is_file() or st.st_nlink != 1
                    or st.st_uid != os.getuid() or st.st_mode & 0o777 != 0o600):
                raise ValueError('Owned single-link regular private600 required')
            if path.name == 'operators':
                allowed = {c+suffix for c in CONTEXTS for suffix in ('_csr.npz', '_bounds.npy', '.json')}
            elif path.name == 'batches':
                allowed = {f'{c}_{o}{suffix}' for c in CONTEXTS for o in range(0, 80, 8)
                    for suffix in ('.log', '_worker.json', '_supervisor.json')}
            else:
                allowed = None
            if allowed is not None and f.name not in allowed:
                raise ValueError('Unknown V2 operator/batch artifact')
            entries[str(f.relative_to(prefix))] = {'bytes': st.st_size,
                'allocated_bytes': st.st_blocks*512, 'sha256': digest(f)}
            group_logical += st.st_size; group_allocated += st.st_blocks*512
        if max(group_logical, group_allocated) > GROUP_CAPS[path.name]:
            raise ValueError('V2 subjournal cap: '+path.name)
        if path.name == 'endpoints':
            previous().journal_inventory(path)
        logical += group_logical; allocated += group_allocated
    if max(logical, allocated) > JOURNAL_CAP:
        raise ValueError('V2 total logical/allocated64MiB cap')
    return entries


def journal_usage(prefix):
    entries = journal_inventory(prefix)
    if not Path(prefix).exists():
        return 0
    dirs = [Path(prefix), *[p for p in Path(prefix).iterdir() if p.is_dir()]]
    return max(sum(p.stat().st_size for p in dirs)+sum(r['bytes'] for r in entries.values()),
        sum(p.stat().st_blocks*512 for p in dirs)+sum(r['allocated_bytes'] for r in entries.values()))


def write_private(prefix, relative, payload, maximum=None):
    prefix = Path(prefix); target = prefix/relative
    if maximum is not None and len(payload) > maximum:
        raise ValueError('Individual private record cap')
    if target.exists() or target.is_symlink():
        raise FileExistsError('Immutable private artifact already exists')
    before = journal_usage(prefix); block = os.statvfs(prefix).f_frsize
    if before+((len(payload)+block-1)//block)*block+block > JOURNAL_CAP:
        raise ValueError('Insufficient private space for full artifact')
    group = relative.split('/')[0]
    if group not in GROUP_CAPS:
        raise ValueError('Fixed subjournal required')
    existing = [p for p in (prefix/group).iterdir() if p.is_file()]
    if sum(p.stat().st_blocks*512 for p in existing)+((len(payload)+block-1)//block)*block+65536 > GROUP_CAPS[group]:
        raise ValueError('Subjournal prewrite cap')
    with os.fdopen(os.open(target, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600), 'wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    journal_inventory(prefix)


def write_private_json(prefix, relative, value, maximum=2097152):
    write_private(prefix, relative, encoded(value), maximum)


def operator_metadata(matrix, bounds, reaction_ids, metabolite_ids, audits):
    matrix = matrix.tocsr(copy=True); matrix.sort_indices()
    b = np.asarray(bounds, dtype='<f8')
    if (matrix.shape != (len(metabolite_ids), len(reaction_ids)) or b.shape != (len(reaction_ids), 2)
            or len(set(reaction_ids)) != len(reaction_ids) or len(set(metabolite_ids)) != len(metabolite_ids)
            or not np.isfinite(matrix.data).all() or not np.isfinite(b).all() or np.any(b[:, 0] > b[:, 1])):
        raise ValueError('Finite common numeric operator/order/bounds required')
    hashes = {'reaction_order_sha256': hashlib.sha256(encoded(reaction_ids)).hexdigest(),
        'metabolite_order_sha256': hashlib.sha256(encoded(metabolite_ids)).hexdigest(),
        'bounds_sha256': hashlib.sha256(b.tobytes()).hexdigest(),
        'CSR_sha256': hashlib.sha256(matrix.data.astype('<f8').tobytes()+
            matrix.indices.astype('<u4').tobytes()+matrix.indptr.astype('<u4').tobytes()).hexdigest(),
        'audits_sha256': hashlib.sha256(encoded(audits)).hexdigest()}
    return {'shape': list(matrix.shape), 'reaction_ids': reaction_ids, 'metabolite_ids': metabolite_ids,
        'audits': audits, 'hashes': hashes}


def store_operator(prefix, context, offset, matrix, bounds, metadata):
    validate_batch(context, offset)
    observed = operator_metadata(matrix, bounds, metadata['reaction_ids'], metadata['metabolite_ids'], metadata['audits'])
    if observed != metadata:
        raise ValueError('Batch numeric operator does not match its supplied metadata')
    if offset:
        existing = load_operator(prefix, context)
        if existing['metadata'] != metadata:
            raise ValueError('A later batch changed common S/order/bounds/audits')
        return
    stream = io.BytesIO()
    matrix = matrix.tocsr(copy=True); matrix.sort_indices()
    np.savez(stream, data=matrix.data.astype('<f8'), indices=matrix.indices.astype('<u4'),
        indptr=matrix.indptr.astype('<u4'), shape=np.asarray(matrix.shape, dtype='<i8'))
    write_private(prefix, f'operators/{context}_csr.npz', stream.getvalue())
    stream = io.BytesIO(); np.lib.format.write_array(stream, np.asarray(bounds, dtype='<f8'), allow_pickle=False)
    write_private(prefix, f'operators/{context}_bounds.npy', stream.getvalue())
    write_private_json(prefix, f'operators/{context}.json', metadata)


def load_operator(prefix, context):
    from scipy.sparse import csr_matrix
    journal_inventory(prefix)
    with np.load(Path(prefix)/'operators'/f'{context}_csr.npz', allow_pickle=False) as a:
        if set(a.files) != {'data', 'indices', 'indptr', 'shape'}:
            raise ValueError('Canonical uncompressed numeric CSR arrays required')
        matrix = csr_matrix((a['data'], a['indices'], a['indptr']), shape=tuple(a['shape']))
    bounds = np.load(Path(prefix)/'operators'/f'{context}_bounds.npy', allow_pickle=False)
    metadata = read(Path(prefix)/'operators'/f'{context}.json')
    observed = operator_metadata(matrix, bounds, metadata['reaction_ids'], metadata['metabolite_ids'], metadata['audits'])
    if observed != metadata:
        raise ValueError('Persisted common operator bytes/metadata disagree')
    return {'matrix': matrix, 'bounds': bounds, 'metadata': metadata}


def reconstruct_endpoints(prefix, context, operator, owners=80):
    endpoints = []
    for index in range(owners):
        name = f'{context}_{index}'
        record = read(Path(prefix)/'endpoints'/(name+'.json'))
        endpoint = dict(record['endpoint'])
        audit = operator['metadata']['audits'][index]
        if any(endpoint.get(k) != audit[k] for k in ('translation_reaction', 'delivery_reaction')):
            raise ValueError('Returned endpoint owner differs from common reference audit')
        for kind, key in [('zero', '_zero_fluxes'), ('peak', '_capacity_fluxes')]:
            path = Path(prefix)/'endpoints'/(name+'_'+kind+'.npy')
            if digest(path) != record['observed_arrays'][kind]['sha256']:
                raise ValueError('Exposed endpoint bytes changed')
            endpoint[key] = np.load(path, allow_pickle=False)
        previous().validate_endpoint(endpoint, len(operator['metadata']['reaction_ids']))
        endpoint['_reaction_ids'] = operator['metadata']['reaction_ids']
        endpoint['_stoichiometry'] = operator['matrix']
        endpoints.append(endpoint)
    return endpoints


def load_demands(prefix, expected_sha256, expected_values):
    path = Path(prefix)/'endpoints'/'derived_demands_mol_s.npy'
    if digest(path) != expected_sha256:
        raise ValueError('Derived demand file changed during batches')
    a = np.load(path, allow_pickle=False)
    expected = np.asarray(expected_values)
    if (a.shape != (6, 10, 80) or a.dtype != np.dtype('<f8') or not np.isfinite(a).all()
            or expected.shape != a.shape or expected.dtype != a.dtype
            or not np.array_equal(a.view(np.uint64), expected.view(np.uint64))):
        raise ValueError('Derived demand values differ from original intake bits')
    return a


def batch_command(protocol, expected, context, offset):
    validate_batch(context, offset)
    return [str(ROOT/'.venv/bin/python'), '-B', str(ROOT/'scripts/run_python.py'), '-B',
        str(ROOT/'scripts/run_cytoplasmic_resources_v2.py'), '--run', str(protocol), '--sha256', expected,
        '--axis-batch', context, '--offset', str(offset)]


def validate_batch_result(record, expected, context, offset, operator_hashes):
    if (record.get('passed') is not True or record.get('protocol_sha256') != expected
            or record.get('context') != context or record.get('offset') != offset
            or record.get('completed_axes') != list(range(offset, offset+8))
            or record.get('all_pins_unchanged_after') is not True
            or record.get('operator_hashes') != operator_hashes):
        raise ValueError('Exact eight-axis child receipt and common operator binding required')


def supervise_batch(watchdog, prefix, command, context, offset, probe):
    validate_batch(context, offset)
    os.umask(0o077)  # The unchanged watchdog creates its fresh log with xb.
    name = f'{context}_{offset}'
    log = Path(prefix)/'batches'/(name+'.log')
    try:
        result = watchdog.supervised(command, log, wall_seconds=360, grace_seconds=5,
            probe=probe, log_cap=BATCH_LIMITS['log_bytes'])
    except Exception as error:
        result = {'passed': False, 'supervisor_error': type(error).__name__+': '+str(error),
            'owned_descendants_remaining_at_exit': watchdog.owned_descendants()}
    result.update(command=command, context=context, offset=offset)
    write_private_json(prefix, 'batches/'+name+'_supervisor.json', result, BATCH_LIMITS['supervisor_receipt_bytes'])
    return result


def cpu_seconds():
    own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime


def resources(plan, extra=0, prelaunch=False):
    authenticate(plan)
    controller = load(ROOT/'scripts/launch_cytoplasmic_resources_v2.py', 'v2_budget_only')
    code = sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
    project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    used = journal_usage(PRIVATE)
    forecast = controller.budget_forecast(read(ROOT/POLICY), code=code+extra, project=project+extra,
        free=free-extra, memory=memory, private=used, prelaunch=prelaunch)
    return {'code_bytes': code+extra, 'project_bytes': project+extra, 'root_free_bytes': free-extra,
        'MemAvailable_bytes': memory, 'private_bytes': used, 'reaped_family_CPU_seconds': cpu_seconds(), **forecast}


def guard(plan, protocol, expected, prelaunch=False):
    authenticate(plan)
    if digest(protocol) != expected:
        raise ValueError('Frozen V2 protocol changed')
    for name, h in plan['approval_sha256'].items():
        if digest(ROOT/name) != h or read(ROOT/name).get('passed') is not True:
            raise ValueError('V2 passed approval changed')
    if cpu_seconds() > LIMITS['CPU_seconds']:
        raise ValueError('Parent plus reaped-child CPU budget')
    return resources(plan, prelaunch=prelaunch)


def write_project(path, value, plan):
    payload = encoded(value)
    if (str(path.relative_to(ROOT)) not in plan['phase_files']
            or len(payload) > plan['project_output_caps'][path.name]
            or sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())+len(payload) > plan['maximum_code_bytes']):
        raise ValueError('Complete V2/project output cap; private artifacts retained')
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def run_batch(protocol, expected, context, offset):
    validate_batch(context, offset)
    plan = read(protocol); require_plan(plan); guard(plan, protocol, expected)
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    name = f'{context}_{offset}'; receipt = PRIVATE/'batches'/(name+'_worker.json')
    if receipt.exists() or receipt.is_symlink():
        raise FileExistsError('No batch retry/overwrite')
    manifest = read(PRIVATE/'endpoints'/'manifest.json')
    if manifest['protocol_sha256'] != expected or manifest['input_sha256'] != plan['input_sha256']:
        raise ValueError('Parent preserved demand manifest required before any native constructor')
    if offset and not read(PRIVATE/'batches'/f'{context}_{offset-8}_worker.json').get('passed'):
        raise ValueError('Fixed prior batch must succeed; no axis drop/reordering')
    started = time.monotonic(); result = {'passed': False, 'failure': None,
        'protocol_sha256': expected, 'context': context, 'offset': offset, 'completed_axes': []}
    try:
        refs = contracts()['references']
        # The only production model/solver construction path in this file.
        from cobra.util.array import create_stoichiometric_matrix
        from vhcell.biosynthesis import capacity_endpoints
        from vhcell.task_assembly_v2 import assemble_reference_tasks
        loader = load(ROOT/'scripts/run_pten_coupling.py', 'batch_native_context_loader')
        models, medium = loader.load_models()
        native = models.pop(context); del models, medium; gc.collect()
        union, audits = assemble_reference_tasks(native, refs)
        if union is not native:
            raise ValueError('Assembler must own and mutate exactly one native context')
        ids = [r.id for r in union.reactions]
        matrix = create_stoichiometric_matrix(union, array_type='lil').tocsr(); matrix.sort_indices()
        bounds = np.asarray([r.bounds for r in union.reactions], dtype='<f8')
        c = CONTEXTS.index(context)
        if matrix.shape != (ROWS[c], COLUMNS[c]) or len(audits) != 80:
            raise ValueError('Identical80-axis source common shape required')
        metadata = operator_metadata(matrix, bounds, ids, [m.id for m in union.metabolites], audits)
        store_operator(PRIVATE, context, offset, matrix, bounds, metadata)
        result['operator_hashes'] = metadata['hashes']
        for index in range(offset, offset+8):
            guard(plan, protocol, expected)
            print('Batch axis', context, index, refs[index]['event'], flush=True)
            endpoint = previous().pure_endpoint(union, audits, index,
                previous().objective_scale(refs[index]), capacity_endpoints)
            previous().save_endpoint(PRIVATE/'endpoints', context, index, endpoint)
            previous().validate_endpoint(endpoint, len(ids))
            if ids != [r.id for r in union.reactions] or not np.array_equal(bounds, np.asarray([r.bounds for r in union.reactions])):
                raise ValueError('Axis selection failed to restore common order/bounds')
            result['completed_axes'].append(index)
            del endpoint; gc.collect()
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
    if any(p.exists() or p.is_symlink() for p in (output, PRIVATE)):
        raise ValueError('Fresh V2 output/private root required')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (3300, 3300))
    output.mkdir(); create_journal(PRIVATE); started = time.monotonic()
    result = {'schema': 'cytoplasmic_resources_result_v2', 'passed': False, 'failure': None,
        'protocol_sha256': expected, 'contexts': {}, 'completed_batches': [],
        'V1_resource_feasibility_passed': False, 'original_snapshot_domain_passed': False,
        'parent_native_models_constructed': 0, 'continuous_biological_envelope': False,
        'new_expression_or_counter_calls': 0, 'source_cell_isoform_assigned': False,
        'experimental_validation': False, 'metabolic_feedback': False, 'exact_capacity_optimality_claimed': False}
    try:
        selected = intake(plan); refs = selected['references']; names = [r['event'] for r in refs]
        previous().save_demands(PRIVATE/'endpoints', selected, expected)
        previous().private_json(PRIVATE/'endpoints', 'manifest.json', {'protocol_sha256': expected,
            'input_sha256': plan['input_sha256'], 'references': refs, 'event_order': names,
            'journal_budget': journal_budget(), 'contract_sha256': plan['contract_sha256']})
        write_project(output/'manifest.json', {'protocol_sha256': expected, 'input_sha256': plan['input_sha256'],
            'approval_sha256': plan['approval_sha256'], 'contract_sha256': plan['contract_sha256'],
            'resources_before': before, 'fixed_batches': batches(), 'V1_resource_feasibility_passed': False}, plan)
        result.update(derived_demand_sha256=digest(PRIVATE/'endpoints'/'derived_demands_mol_s.npy'),
            derived_rate_SHA256_by_case=selected['derived_rate_SHA256_by_case'], derivation=selected['derivation'],
            zero_sampled_owners=[n for n, q in zip(names, selected['observed_max']) if q == 0],
            positive_sampled_owners=int(np.count_nonzero(selected['observed_max'] > 0)))
        watch = load(ROOT/'scripts/supervise_lm_payloads.py', 'owned_batch_watchdog')
        for batch in batches():
            context, offset = batch['context'], batch['offset']
            guard(plan, protocol, expected)
            print('Starting fixed fresh batch', context, offset, flush=True)
            supervised = supervise_batch(watch, PRIVATE, batch_command(protocol, expected, context, offset),
                context, offset, lambda: guard(plan, protocol, expected))
            if supervised.get('passed') is not True or supervised.get('owned_descendants_remaining_at_exit') != []:
                raise ValueError('Fixed batch failed/retained a child; no retry or adaptive axis removal')
            child = read(PRIVATE/'batches'/f'{context}_{offset}_worker.json')
            validate_batch_result(child, expected, context, offset,
                read(PRIVATE/'operators'/f'{context}.json')['hashes'])
            result['completed_batches'].append(batch)
            print('Completed fixed fresh batch', context, offset, flush=True)
        # Generic helper imports may import Cobra definitions. No native model
        # or solver is constructed in the parent; all inputs here are numerical.
        from vhcell.joint_resources import prepare_joint_certificate
        demands = load_demands(PRIVATE, result['derived_demand_sha256'], selected['derived_rates'])
        converted = np.asarray([[previous().requests(row) for row in case] for case in demands])
        for context in CONTEXTS:
            operator = load_operator(PRIVATE, context)
            endpoints = reconstruct_endpoints(PRIVATE, context, operator)
            certificate = prepare_joint_certificate(endpoints, operator['matrix'], operator['bounds'])
            report = previous().admissions(certificate, converted, converted.max(axis=(0, 1)))
            result['contexts'][context] = {'capacities': [e['capacity'] for e in endpoints],
                'operator_hashes': operator['metadata']['hashes'], **report}
            if not report['passed']:
                raise ValueError('Unchanged284-witness joint primal admission failed')
            del operator, endpoints, certificate; gc.collect()
        result.update(passed=True, references=refs,
            cost_vectors=previous().legacy().ledger(refs, np.zeros(80), names=names)['per_event'])
    except Exception as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
    try:
        result['resources_after'] = guard(plan, protocol, expected); result['all_pins_unchanged_after'] = True
    except Exception as error:
        result.update(passed=False, integrity_or_resource_failure=type(error).__name__+': '+str(error))
    try:
        result['private_journal'] = {'path': str(PRIVATE), 'inventory': journal_inventory(PRIVATE),
            'maximum_logical_or_allocated_bytes': journal_usage(PRIVATE)}
    except Exception as error:
        result.update(passed=False, private_inventory_failure=type(error).__name__+': '+str(error))
    result.update(elapsed_seconds=time.monotonic()-started, reaped_family_CPU_seconds=cpu_seconds(),
        preservation_scope='All exposed zero/peak arrays before caller checks; unchanged helper-internal withheld arrays unavailable. Numeric common operators once/context; no duplicate endpoint basis.')
    write_project(output/'summary.json', result, plan)
    print(json.dumps({'passed': result['passed'], 'failure': result['failure'], 'summary_sha256': digest(output/'summary.json')}), flush=True)
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    parser.add_argument('--axis-batch', choices=CONTEXTS); parser.add_argument('--offset', type=int)
    args = parser.parse_args()
    if (args.axis_batch is None) != (args.offset is None):
        parser.error('--axis-batch and --offset are required together')
    raise SystemExit(run_batch(args.run, args.sha256, args.axis_batch, args.offset)
        if args.axis_batch is not None else run(args.run, args.sha256))
