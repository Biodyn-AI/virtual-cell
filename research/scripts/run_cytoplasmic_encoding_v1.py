"""One bounded exact-version RefSeq batch; reference validation, no models."""
import argparse
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vhcell.cytoplasmic_encoding import REFERENCE_PAIRS, contracts_from_ledger, validate_batch

PHASE = 'cytoplasmic_encoding_v1'
RUN_DIRECTORY = 'runs/'+PHASE
PRIVATE = Path('/home/ubuntu/.cache/vhcell-cytoplasmic-encoding-v1')
BODY_LIMIT = 2097152
POLICY = 'results/resource_budget_phase_v40.json'
POLICY_SHA = 'd9fe7855067aa55328ffd9ec227a542780eea9d1953bab959da60a49024df17c'
MANE = 'results/mane_sequence_audit.json'
URL = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?'+urllib.parse.urlencode({
    'db': 'nuccore', 'id': ','.join(p[1] for p in REFERENCE_PAIRS), 'rettype': 'gb', 'retmode': 'text'})
APPROVALS = ('results/cytoplasmic_encoding_root_review_v1.json',
             'results/cytoplasmic_encoding_prelaunch_review_v1.json')
FIXED = {POLICY: POLICY_SHA,
    MANE: 'd26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
    'scripts/audit_pten_compatibility.py': 'd110f24bc4cd7164109b0be1fa4d82adb9448022ee809db2bba51c0067e82f60',
    'scripts/audit_pik3c2a_encoding_v1.py': '9676a6df2e5e61c0f6837fb56b82957493c82b57087d8f13e1b9588bf9d4abbf',
    'tests/test_pik3c2a_encoding_v1.py': '83fccad669faec73e23f0aeee152c9bc7353672a7906eb0b82a3886ddbcc48d2'}
INPUTS = (*FIXED, 'src/vhcell/__init__.py', 'src/vhcell/cytoplasmic_encoding.py',
    'tests/test_cytoplasmic_encoding.py', 'scripts/run_cytoplasmic_encoding_v1.py',
    'tests/test_cytoplasmic_encoding_worker_v1.py', 'docs/CYTOPLASMIC_ENCODING_PLAN.md',
    'scripts/launch_source_audit_v1.py', 'tests/test_source_audit_launcher_v1.py',
    'code_history/review_cytoplasmic_encoding_root_v1.py',
    'scripts/run_python.py', 'scripts/supervise_lm_payloads.py', 'requirements.lock.txt')
LIMITS = {'CPU_seconds': 60, 'child_wall_seconds': 120, 'whole_wall_seconds': 150,
    'RSS_bytes': 536870912, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def contracts():
    if digest(ROOT/MANE) != FIXED[MANE]:
        raise ValueError('Retained MANE ledger changed')
    return contracts_from_ledger(read(ROOT/MANE), REFERENCE_PAIRS)


def profile_contract():
    return {'schema': PHASE, 'run_directory': RUN_DIRECTORY, 'limits': dict(LIMITS),
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': 3145728},
        'maximum_code_bytes': 262144, 'project_output_caps': {'manifest.json': 8192, 'summary.json': 65536},
        'source_contract': {'url': URL, 'maximum_requests': 1, 'body_limit': BODY_LIMIT,
            'sentinel_bytes': 1, 'redirects': False, 'automatic_retries': False,
            'retained_records': 36, 'response_order_used_for_identity': False},
        'encoding_contract': 'Exact same MANE row NM/NP pair; ordinary complete simple sense CDS, codon_start1/table1, AUG/terminal stop, no internal stop/exception/ambiguous sequence. Whole RNA and complete translated protein match retained lengths, counts and SHA256. No alternative-reference repair or source-cell isoform assignment.'}


def require_plan(plan, frozen=True):
    if (any(plan.get(k) != v for k, v in profile_contract().items())
            or plan.get('contracts') != contracts() or set(plan.get('input_sha256', {})) != set(INPUTS)
            or plan.get('status') not in ['DRAFT', 'FROZEN']
            or not isinstance(plan.get('phase_files'), list)
            or len(set(plan['phase_files'])) != len(plan['phase_files'])
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in plan['phase_files'])
            or not {RUN_DIRECTORY+'/manifest.json', RUN_DIRECTORY+'/summary.json'} <= set(plan['phase_files'])):
        raise ValueError('Exact encoding plan, contracts and complete inventory required')
    if frozen and (plan['status'] != 'FROZEN' or set(plan.get('approval_sha256', {})) != set(APPROVALS)):
        raise ValueError('Frozen root/peer approved encoding plan required')


def authenticate(plan):
    if any(plan['input_sha256'].get(n) != h for n, h in FIXED.items()):
        raise ValueError('Fixed provenance pin changed')
    for name, checksum in plan['input_sha256'].items():
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != checksum:
            raise ValueError('Pinned encoding input changed: '+name)


def private_inventory():
    if PRIVATE.is_symlink():
        raise ValueError('Private cache alias forbidden')
    if not PRIVATE.exists():
        return {}, 0, 0
    stat = PRIVATE.stat()
    if not PRIVATE.is_dir() or stat.st_uid != 1000 or stat.st_mode & 0o777 != 0o700:
        raise ValueError('Owned private directory700 required')
    entries = {}; logical = stat.st_size; allocated = stat.st_blocks*512
    for path in PRIVATE.iterdir():
        s = path.lstat()
        if (path.name != 'batch.gb' or path.is_symlink() or not path.is_file()
                or s.st_uid != 1000 or s.st_nlink != 1 or s.st_mode & 0o777 != 0o600):
            raise ValueError('Single private regular batch600 required')
        entries[path.name] = {'bytes': s.st_size, 'sha256': digest(path)}
        logical += s.st_size; allocated += s.st_blocks*512
    if max(logical, allocated) > 3145728:
        raise ValueError('Private logical/allocated3MiB cap')
    return entries, logical, allocated


def resources(plan, extra=0, prelaunch=False):
    authenticate(plan)
    spec = importlib.util.spec_from_file_location('encoding_budget_only', ROOT/'scripts/launch_source_audit_v1.py')
    launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
    own = sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())+extra
    project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+extra
    free = shutil.disk_usage(ROOT).free-extra
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    _, logical, allocated = private_inventory()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if rss > LIMITS['RSS_bytes']:
        raise ValueError('Worker RSS cap')
    forecast = launcher.budget_forecast(read(ROOT/POLICY), PHASE, code=own, project=project, free=free,
        memory=memory, private=max(logical, allocated), private_cap=3145728, prelaunch=prelaunch)
    return dict(code_bytes=own, project_bytes=project, root_free_bytes=free, MemAvailable_bytes=memory,
        private_logical_bytes=logical, private_allocated_bytes=allocated, self_peak_RSS_bytes=rss, **forecast)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, status, message, headers, target):
        return None


def read_response(response, sink, limit=BODY_LIMIT):
    """Keep every requested prefix byte, including IncompleteRead.partial."""
    body = bytearray(); failure = None; eof = False
    def retain(block):
        body.extend(block); sink.write(block); sink.flush()
    try:
        while len(body) < limit+1:
            block = response.read(min(4096, limit+1-len(body)))
            if not block:
                eof = True; break
            retain(block)
    except http.client.IncompleteRead as error:
        retain(error.partial[:limit+1-len(body)]); failure = 'IncompleteRead'
    except Exception as error:
        failure = type(error).__name__
    headers = {n: response.headers.get(n) for n in
               ['Content-Type', 'Content-Length', 'Content-Encoding', 'Date', 'ETag', 'Last-Modified']}
    oversized = any(v is not None and len(v) > 256 for v in headers.values())
    return bytes(body), {'status': response.status, 'final_URL': response.geturl(),
        'headers': {n: v[:256] if v is not None else None for n, v in headers.items()},
        'header_value_oversized': oversized, 'body_complete': eof and len(body) <= limit and failure is None,
        'read_error': failure, 'body_bytes': len(body), 'body_sha256': hashlib.sha256(body).hexdigest()}


def require_http(meta):
    if (meta['status'] != 200 or meta['final_URL'] != URL or not meta['body_complete']
            or meta['header_value_oversized'] or meta['headers']['Content-Encoding'] not in [None, '', 'identity']
            or meta['headers']['Content-Length'] not in [None, str(meta['body_bytes'])]):
        raise ValueError('Complete exact identity HTTP200 required; no retries or redirects')


def write_project(path, value, plan):
    body = (json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if (str(path.relative_to(ROOT)) not in plan['phase_files']
            or len(body) > plan['project_output_caps'][path.name]
            or len(body)+sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file()) > plan['maximum_code_bytes']):
        raise ValueError('Registered output or complete phase cap; private body preserved')
    with path.open('xb') as stream:
        stream.write(body); stream.flush(); os.fsync(stream.fileno())


def run(protocol, expected):
    plan = read(protocol); require_plan(plan)
    if digest(protocol) != expected:
        raise ValueError('Frozen protocol digest changed')
    def approvals():
        authenticate(plan)
        if digest(protocol) != expected:
            raise ValueError('Protocol changed')
        for name, checksum in plan['approval_sha256'].items():
            if digest(ROOT/name) != checksum or read(ROOT/name).get('passed') is not True:
                raise ValueError('Passed approval changed')
    approvals(); before = resources(plan, prelaunch=True)
    output = ROOT/RUN_DIRECTORY
    if any(p.exists() or p.is_symlink() for p in [output, PRIVATE]):
        raise ValueError('Fresh once-only batch paths required')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    output.mkdir(); PRIVATE.mkdir(mode=0o700)
    started = time.monotonic(); body = b''; http = {}; batch = None; failure = None
    manifest = {'protocol_sha256': expected, 'input_sha256': plan['input_sha256'],
        'approval_sha256': plan['approval_sha256'], 'requested_accessions': [r['RNA_accession'] for r in plan['contracts']],
        'source_contract': plan['source_contract'], 'resources_before': before}
    write_project(output/'manifest.json', manifest, plan)
    try:
        request = urllib.request.Request(URL, headers={'Accept-Encoding': 'identity',
            'User-Agent': 'vhcell-reference-encoding/1.0'}, method='GET')
        with (PRIVATE/'batch.gb').open('xb') as sink:
            try:
                response = urllib.request.build_opener(NoRedirect()).open(request, timeout=30)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                body, http = read_response(response, sink)
            os.fsync(sink.fileno())
        require_http(http)
        batch = validate_batch(body.decode('utf-8'), plan['contracts'])
        if not batch['passed']:
            raise ValueError('At least one exact reference encoding failed; raw complete response retained')
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
    try:
        approvals(); after = resources(plan)
        if time.monotonic()-started > 120:
            raise ValueError('Worker wall budget exceeded')
    except Exception as error:
        after = {'guard_error': type(error).__name__+': '+str(error)}
        failure = failure or {'type': type(error).__name__, 'message': str(error)}
    entries, logical, allocated = private_inventory()
    result = {'schema': 'cytoplasmic_encoding_result_v1', 'passed': failure is None, 'failure': failure,
        'protocol_sha256': expected, 'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'HTTP': http, 'batch': batch, 'private_journal': {'path': str(PRIVATE), 'inventory': entries,
            'logical_bytes': logical, 'allocated_bytes': allocated}, 'resources_before': before, 'resources_after': after,
        'elapsed_seconds': time.monotonic()-started, 'source_cell_isoform_assigned': False,
        'model_or_rate_calls': 0, 'redirects_followed': 0, 'automatic_retries': 0,
        'publisher_checksum_available': False,
        'hash_basis': 'One fresh official versioned RefSeq response; complete RNA and annotated/CDS-translated protein corroborate retained same-row MANE hashes/counts. Not a publisher-checksum or source-cell isoform assignment.'}
    write_project(output/'summary.json', result, plan)
    print(json.dumps({'passed': result['passed'], 'summary_sha256': digest(output/'summary.json')}))
    return int(not result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    args = parser.parse_args(); raise SystemExit(run(args.run, args.sha256))
