"""Acquire two pinned archived records; keep content opaque after byte hashing."""
from functools import lru_cache
import argparse
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PHASE = 'unisave_historical_content_v1'
RESULT = 'results/unisave_historical_content_v1.json'
POLICY = 'results/resource_budget_phase_v72.json'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-unisave-historical-content-v1')
JOURNAL_CAP = 1048576
BODY_CAP, RECEIVED_CAP = 131072, 131073
AUTHOR_FILES = ('scripts/acquire_unisave_historical_content_v1.py',
    'tests/test_unisave_historical_content_v1.py', 'docs/UNISAVE_HISTORICAL_CONTENT_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_unisave_historical_content_root_v1.py'
SAVED_PRODUCER = 'code_history/review_unisave_historical_content_saved_v1.py'
APPROVALS = ('results/unisave_historical_content_root_review_v1.json',
    'results/unisave_historical_content_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/unisave_historical_content_saved_review_v1.json',
    'models/unisave_historical_content_draft_v1.json', 'models/unisave_historical_content_v1.json',
    *APPROVALS, RESULT, 'results/unisave_historical_content_preservation_v1.json')
UTILITY = 'scripts/inspect_unisave_reference_metadata_v1.py'
METADATA_RESULT = 'results/unisave_reference_metadata_v1.json'
METADATA_CLOSURE = 'results/unisave_reference_metadata_preservation_v1.json'
FIXED_PINS = {
    POLICY: 'f0ff691963b57f0a97753e954b4fcfdcb0063a9bff85f8498619548f8ac2165d',
    UTILITY: '4bd554e5c52ba478bf599c0be60344c8433e0430a6145d5515f50733eab252d6',
    METADATA_RESULT: '5d1f223834bf667c26ecef13e0dc94445d0662bd0f71222d1d1fb99efd5fe1b4',
    METADATA_CLOSURE: '52a04131b914d652da126e6afb0510a15aef5bf310f17adab495dc8dd43d2f92'}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
LIMITS = {'CPU_seconds': 30, 'whole_wall_seconds': 60, 'request_wall_seconds': 15,
    'RSS_bytes': 268435456, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
REQUESTS = tuple({'accession': parent, 'entryVersion': version, 'sequenceVersion': sequence,
    'metadata_record_sha256': checksum,
    'URL': 'https://rest.uniprot.org/unisave/'+parent+'?format=json&includeContent=true&versions='+str(version)+
        '&download=false&uniqueSequences=false', 'output': parent+'_v'+str(version)+'.json'}
    for parent, version, sequence, checksum in (
        ('P60484', 166, 1, 'e6e1144baab0e482a62d39d0e17603167a69d7c50023877cb6834c388f7a86d7'),
        ('P23443', 182, 2, '69511decaade7d997fc075930334bccef792dd4f52ac17568a9cacf11a69e973')))
RAW_FILES = tuple(request['output'] for request in REQUESTS)
PRIVATE_FILES = (*RAW_FILES, 'inventory.json')
HEADERS = {'Accept': 'application/json', 'Accept-Encoding': 'identity'}
REQUIRED = frozenset(('accession', 'database', 'entryVersion', 'sequenceVersion', 'name',
    'firstRelease', 'lastRelease', 'firstReleaseDate', 'lastReleaseDate'))
OPTIONAL = frozenset(('deleted', 'deletedReason', 'replacingAcc', 'mergedTo'))
class AuditError(ValueError):
    """Stable error codes only; never include response text in diagnostics."""
    def __init__(self, code): self.code = code; super().__init__(code)


class ScopeError(AuditError): pass
class ResourceError(AuditError): pass


def need(condition, code, kind=AuditError):
    if not condition: raise kind(code)


@lru_cache(maxsize=1)
def utility():
    """Reuse only immutable generic helpers; import has no data/network effects."""
    need(digest(ROOT/UTILITY) == FIXED_PINS[UTILITY], 'UTILITY_DIGEST')
    spec = importlib.util.spec_from_file_location('held_unisave_utilities', ROOT/UTILITY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encoded(value): return utility().encoded(value)
def contract_digest(value): return utility().contract_digest(value)
def read(path): return utility().read(path)
def request_alarm(seconds): return utility().request_alarm(seconds)
def NoRedirect(): return utility().NoRedirect()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''): checksum.update(chunk)
    return checksum.hexdigest()


def parse_capture(raw, expected):
    """Bind metadata exactly; content is only decoded to strict UTF8 length/hash."""
    need(type(raw) is bytes and len(raw) <= BODY_CAP, 'BODY_TOO_LARGE')
    def pairs(items):
        value = {}
        for key, item in items:
            need(key not in value, 'JSON_DUPLICATE_KEY')
            value[key] = item
        return value
    def bad_number(value): raise AuditError('JSON_NUMBER')
    try:
        payload = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
            parse_float=bad_number, parse_constant=bad_number)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise AuditError('JSON_FORMAT') from None
    need(type(payload) is dict and set(payload) == {'results'}, 'UNEXPECTED_FIELDS', ScopeError)
    rows = payload['results']
    need(type(rows) is list and len(rows) == 1, 'EXACTLY_ONE_RECORD')
    row = rows[0]
    need(type(row) is dict and not (set(row)-REQUIRED-OPTIONAL-{'content'}), 'UNEXPECTED_FIELDS', ScopeError)
    need(REQUIRED|{'content'} <= set(row), 'REQUIRED_FIELDS')
    for field in REQUIRED-{'entryVersion', 'sequenceVersion'}:
        need(type(row[field]) is str and bool(row[field]), 'METADATA_FIELD_TYPE')
    for field in ('entryVersion', 'sequenceVersion'):
        need(type(row[field]) is int and 0 < row[field] <= 2147483647, 'METADATA_FIELD_TYPE')
    if 'deleted' in row: need(type(row['deleted']) is bool, 'METADATA_FIELD_TYPE')
    if 'deletedReason' in row: need(type(row['deletedReason']) is str, 'METADATA_FIELD_TYPE')
    for field in ('replacingAcc', 'mergedTo'):
        if field in row:
            need(type(row[field]) is list and all(type(item) is str and item for item in row[field]), 'METADATA_FIELD_TYPE')
    need(all(row[key] == expected[key] for key in ('accession', 'entryVersion', 'sequenceVersion'))
        and row['database'] == 'Swiss-Prot', 'ARCHIVED_IDENTITY')
    metadata = {key: value for key, value in row.items() if key != 'content'}
    metadata_sha = contract_digest(metadata)
    need(metadata_sha == expected['metadata_record_sha256'], 'METADATA_FINGERPRINT')
    need(type(row['content']) is str, 'CONTENT_TYPE')
    try: opaque_bytes = row['content'].encode('utf-8')
    except UnicodeError: raise AuditError('CONTENT_UTF8') from None
    return {'schema': 'unisave_historical_opaque_content_v1',
        **{key: row[key] for key in ('accession', 'entryVersion', 'sequenceVersion')},
        'metadata_record_sha256': metadata_sha, 'content_utf8_bytes': len(opaque_bytes),
        'content_utf8_sha256': hashlib.sha256(opaque_bytes).hexdigest(), 'content_interpreted': False}


def contracts():
    """Constants only: no metadata/cache/API or archived-content activation."""
    return {'schema': 'unisave_historical_content_contract_v1',
        'requests': [dict(item) for item in REQUESTS], 'request_headers': dict(HEADERS),
        'source_repository': 'https://github.com/ebi-uniprot/uniprot-rest-api',
        'source_commit': '8073ae7918cd1b6622b1f322fecb2ada553f4f1c',
        'source_paths': ['unisave-rest/src/main/java/org/uniprot/api/unisave/'+path for path in
            ('controller/UniSaveController.java', 'request/UniSaveRequest.java', 'model/UniSaveEntry.java',
             'service/impl/UniSaveServiceImpl.java')],
        'accepted_metadata_result_sha256': FIXED_PINS[METADATA_RESULT],
        'accepted_metadata_closure_sha256': FIXED_PINS[METADATA_CLOSURE],
        'canonical_metadata': 'UTF8 ensure_ascii=False sort_keys=True compact JSON plus newline; remove only content',
        'content_scope': 'strict UTF8 byte length and SHA256 only; empty string allowed; no line/annotation/sequence interpretation',
        'historical_content_requested': True, 'historical_content_interpreted': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 163840, 'maximum_result_bytes': 8192,
        'independent_saved_review_maximum_bytes': 32768, 'result_path': RESULT,
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': JOURNAL_CAP},
        'accepted_response_bytes_each': BODY_CAP, 'received_retained_prefix_bytes_each': RECEIVED_CAP,
        'received_retained_total_bytes': 2*RECEIVED_CAP, 'limits': dict(LIMITS),
        'scope': 'Two exact archived parent versions only, full stripped metadata fingerprints bound. Content opaque UTF8 length/SHA only. No annotation/sequence interpretation, FASTA, TXT, diff, redirect, retry, cell-isoform or paper-database identity claim.'}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT', 'FROZEN') and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('content_contract_sha256', ''))), 'PLAN_CONTRACT')
    if frozen:
        need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'FROZEN_APPROVALS')


def verify_map(mapping):
    for name, checksum in mapping.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
            and digest(path) == checksum, 'PUBLIC_PIN_CHANGED')


def authenticate(plan):
    need(all(plan['input_sha256'].get(name) == value for name, value in FIXED_PINS.items()), 'FIXED_INPUT_PINS')
    verify_map(plan['input_sha256'])


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    need(all(read(ROOT/name)['passed'] is True for name in APPROVALS), 'APPROVAL_PASSED')


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = policy['open_phases'][PHASE]['maximum_complete_project_bytes']-code
    future += sum(row['remaining_bytes'] for name, row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    private_reserve = sum(policy.get('new_private_caches', {}).values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF); free = shutil.disk_usage(ROOT).free
    need(0 <= code <= 163840 and project+future < policy['maximum_project_path_visible_bytes']
        and free-extra-future-private_reserve >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < 30,
        'RESOURCE_LIMIT', ResourceError)
    return {'complete_phase_bytes_plus_pending': code, 'project_bytes_plus_pending': project,
        'remaining_project_bytes': future, 'reserved_private_bytes': private_reserve,
        'free_bytes_after_pending': free-extra, 'MemAvailable_bytes': memory,
        'CPU_seconds': usage.ru_utime+usage.ru_stime}


def create_private(directory):
    need(not directory.exists() and not directory.is_symlink(), 'FRESH_PRIVATE_DIRECTORY')
    directory.mkdir(mode=0o700)
    for name in RAW_FILES:
        descriptor = os.open(directory/name, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
        os.close(descriptor)


def private_snapshot(directory):
    status = directory.lstat()
    need(not directory.is_symlink() and directory.resolve() == directory and stat.S_ISDIR(status.st_mode)
        and status.st_uid == os.getuid() and stat.S_IMODE(status.st_mode) == 0o700, 'PRIVATE_DIRECTORY')
    names = {path.name for path in directory.iterdir()}
    need(set(RAW_FILES) <= names <= set(PRIVATE_FILES), 'PRIVATE_FILE_SET')
    files = {}; logical, allocated = status.st_size, status.st_blocks*512
    for name in names:
        path = directory/name; status = path.lstat()
        need(not path.is_symlink() and stat.S_ISREG(status.st_mode) and status.st_nlink == 1
            and status.st_uid == os.getuid() and stat.S_IMODE(status.st_mode) == 0o600, 'PRIVATE_FILE_MODE')
        logical += status.st_size; allocated += status.st_blocks*512
        files[name] = {'bytes': status.st_size, 'allocated_bytes': status.st_blocks*512, 'sha256': digest(path)}
    need(max(logical, allocated) <= JOURNAL_CAP, 'PRIVATE_CAP', ResourceError)
    return {'files': files, 'logical_bytes': logical, 'allocated_bytes': allocated}


def failure(error):
    return {'code': error.code} if isinstance(error, AuditError) else utility().failure(error)


def initial_request(item):
    return {**item, 'attempted': False, 'http_status': None, 'response_headers': {},
        'final_URL_sha256': None, 'final_URL_matches': None,
        'received_bytes': 0, 'raw_sha256': hashlib.sha256(b'').hexdigest(),
        'transport_complete': False, 'opaque_capture_passed': False, 'opaque_capture': None, 'failure': None}


def fetch_parent(record, directory, opener, guard, remaining):
    request = urllib.request.Request(record['URL'], headers=HEADERS, method='GET')
    record['attempted'] = True; response = None
    with request_alarm(min(15.0, remaining())):
        primary_failed = True
        try:
            try: response = opener(request, timeout=min(15.0, remaining()))
            except urllib.error.HTTPError as error: response = error
            record['http_status'] = getattr(response, 'status', getattr(response, 'code', None))
            final_url = response.geturl()
            need(type(final_url) is str, 'HTTP_FINAL_URL')
            record['final_URL_sha256'] = hashlib.sha256(final_url.encode('utf-8')).hexdigest()
            record['final_URL_matches'] = final_url == record['URL']
            chosen = {'content-type', 'content-encoding', 'content-length', 'etag', 'last-modified', 'date'}
            for key, value in response.headers.items():
                if key.lower() in chosen:
                    need(type(value) is str and len(value.encode('utf-8')) <= 256, 'HTTP_HEADER_BYTES')
                    record['response_headers'][key.lower()] = value
            # Reject an unapproved response envelope without reading its body.
            need(record['final_URL_matches'], 'HTTP_FINAL_URL')
            need(record['http_status'] == 200, 'HTTP_STATUS')
            headers = record['response_headers']
            need(headers.get('content-encoding', 'identity').lower() in ('', 'identity'), 'HTTP_ENCODING')
            need(headers.get('content-type', '').split(';')[0].strip().lower() == 'application/json', 'HTTP_CONTENT_TYPE')
            declared = headers.get('content-length')
            if declared is not None:
                need(re.fullmatch('[0-9]+', declared) is not None and int(declared) <= BODY_CAP, 'HTTP_LENGTH')
            with (directory/record['output']).open('ab') as stream:
                def save(chunk, requested):
                    need(type(chunk) is bytes and len(chunk) <= requested, 'HTTP_READ_BOUND')
                    need(record['received_bytes']+len(chunk) <= RECEIVED_CAP, 'RECEIVED_CAP', ResourceError)
                    stream.write(chunk); stream.flush(); os.fsync(stream.fileno())
                    record['received_bytes'] += len(chunk)
                while True:
                    amount = min(65536, RECEIVED_CAP-record['received_bytes'])
                    try: chunk = response.read(amount)
                    except http.client.IncompleteRead as error:
                        save(error.partial, amount); raise AuditError('INCOMPLETE_READ') from None
                    need(type(chunk) is bytes and len(chunk) <= amount, 'HTTP_READ_BOUND')
                    if not chunk:
                        record['transport_complete'] = True; break
                    save(chunk, amount)
                    need(record['received_bytes'] <= BODY_CAP, 'BODY_TOO_LARGE')
                    guard()
            guard()
            if declared is not None: need(int(declared) == record['received_bytes'], 'HTTP_LENGTH')
            record['opaque_capture'] = parse_capture((directory/record['output']).read_bytes(), record)
            record['opaque_capture_passed'] = True
            primary_failed = False
        finally:
            if response is not None:
                try: response.close()
                except Exception:
                    # A secondary close error cannot weaken a primary scope stop.
                    if not primary_failed: raise


def inspect_parents(directory, opener, guard, remaining, *, requests=REQUESTS):
    records = [initial_request(item) for item in requests]; fatal = None
    for record in records:
        try:
            need(remaining() > 0, 'WHOLE_DEADLINE', ResourceError); guard()
            fetch_parent(record, directory, opener, guard, remaining)
        except (ScopeError, ResourceError) as error:
            record['failure'] = failure(error); fatal = {**failure(error), 'accession': record['accession']}
        except TimeoutError:
            record['failure'] = {'code': 'REQUEST_TIMEOUT'}
        except Exception as error:
            record['failure'] = failure(error)
        finally:
            if record['failure'] is not None:
                record.update(opaque_capture_passed=False, opaque_capture=None)
            record['raw_sha256'] = digest(directory/record['output'])
        if fatal is not None: break
    return {'requests': records, 'failure': fatal}


def exclusive_write(path, payload):
    descriptor = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def finish_private(directory, report):
    """Keep the pre-final-check outcome and full transport records privately."""
    report['inventory_finalized'] = False
    try:
        snapshot = private_snapshot(directory)
        report['private_journal'] = snapshot
        need(set(snapshot['files']) == set(RAW_FILES), 'FRESH_PRIVATE_INVENTORY')
        inventory = {'schema': 'unisave_historical_content_inventory_v1',
            **{key: report[key] for key in ('protocol_sha256', 'content_contract_sha256',
                'input_sha256', 'approval_sha256', 'requests', 'opaque_acquisition_passed')},
            'failure': report['run_failure'], 'outputs': snapshot['files'],
            'historical_content_requested': True}
        payload = encoded(inventory); need(len(payload) <= 65536, 'INVENTORY_CAP')
        exclusive_write(directory/'inventory.json', payload)
        report['private_journal'] = private_snapshot(directory)
        report['inventory_finalized'] = True
    except Exception as error:
        report.update(passed=False, failure=failure(error), private_inventory_failure=failure(error))
        try:
            report['private_journal'] = private_snapshot(directory)
        except Exception as snapshot_error:
            report.update(private_journal=None, private_snapshot_failure=failure(snapshot_error))


def compact_public(report):
    public = dict(report)
    if 'requests' in report:
        public['requests'] = [{**{key: value for key, value in item.items() if key != 'response_headers'},
            'response_headers_sha256': contract_digest(item['response_headers'])} for item in report['requests']]
    return public


def write_public(path, report, final_guard):
    """A late live-floor failure changes the verdict, never suppresses its receipt."""
    if report['passed']:
        try: final_guard(len(encoded(compact_public(report))))
        except Exception as error:
            report.update(passed=False, failure=failure(error), final_check_failure=failure(error))
    payload = encoded(compact_public(report))
    if len(payload) > 8192:
        # Full request records are already in the private inventory. Retain a
        # bounded false receipt rather than suppressing evidence of a cap fail.
        public = {key: report[key] for key in ('schema', 'protocol_sha256', 'content_contract_sha256',
            'input_sha256', 'approval_sha256', 'private_journal', 'run_failure', 'inventory_finalized',
            'private_inventory_failure', 'private_snapshot_failure', 'final_check_failure') if key in report}
        public.update(passed=False, failure={'code': 'RESULT_CAP'},
            full_public_candidate_bytes=len(payload), full_public_candidate_sha256=hashlib.sha256(payload).hexdigest())
        report.update(passed=False, failure=public['failure']); payload = encoded(public)
    need(len(payload) <= 8192, 'BOUNDED_FAILURE_RESULT_CAP')
    exclusive_write(path, payload)


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    need(digest(protocol) == expected_sha, 'PROTOCOL_DIGEST')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    metadata_sha = contract_digest(contracts())
    need(metadata_sha == plan['content_contract_sha256'], 'METADATA_CONTRACT')
    need(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'FRESH_PUBLIC_RESULT')
    before = resources(plan, prelaunch=True)
    create_private(PRIVATE)
    def remaining(): return 60.0-(time.monotonic()-started)
    def guard():
        need(remaining() > 0, 'WHOLE_DEADLINE', ResourceError); resources(plan)
    records = [initial_request(item) for item in REQUESTS]; failed = None
    try:
        opened = urllib.request.build_opener(NoRedirect()).open
        outcome = inspect_parents(PRIVATE, opened, guard, remaining)
        records, failed = outcome['requests'], outcome['failure']
        authenticate(plan); verify_approvals(plan); guard()
    except Exception as error: failed = failure(error)
    capture_passed = all(record['opaque_capture_passed'] for record in records)
    if failed is None and not capture_passed: failed = {'code': 'ONE_OR_MORE_PARENT_CAPTURES_FAILED'}
    report = {'schema': 'unisave_historical_content_result_v1', 'passed': failed is None and capture_passed,
        'failure': failed, 'run_failure': failed, 'final_check_failure': None,
        'protocol_sha256': expected_sha, 'content_contract_sha256': metadata_sha,
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'requests': records, 'opaque_acquisition_passed': capture_passed,
        'private_journal': None, 'resources_before': before,
        'actual_HTTP_requests': sum(record['attempted'] for record in records),
        'received_retained_total_bytes': sum(record['received_bytes'] for record in records),
        'redirects_followed': 0, 'retries': 0, 'historical_content_requested': True,
        'historical_content_interpreted': False, 'historical_annotation_or_sequence_identity_validated': False,
        'paper_search_database_identity_validated': False, 'source_cell_isoform_usage_inferred': False,
        'elapsed_seconds': time.monotonic()-started, 'all_public_pins_unchanged_after': False}
    try:
        authenticate(plan); verify_approvals(plan); report['all_public_pins_unchanged_after'] = True
    except Exception as error: report.update(passed=False, failure=failure(error), run_failure=failure(error))
    finish_private(PRIVATE, report)
    write_public(ROOT/RESULT, report, lambda pending:
        (authenticate(plan), verify_approvals(plan), guard(), resources(plan, extra=pending)))
    print(json.dumps({'passed': report['passed'], 'result_sha256': digest(ROOT/RESULT),
        'actual_HTTP_requests': report['actual_HTTP_requests']}))
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(0 if run(ROOT/arguments.run, arguments.sha256) else 1)
