"""Frozen, metadata-only UniSave histories; never request archived entry content."""
from contextlib import contextmanager
from datetime import date
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PHASE = 'unisave_reference_metadata_v1'
RESULT = 'results/unisave_reference_metadata_v1.json'
POLICY = 'results/resource_budget_phase_v71.json'
PRIVATE = Path('/home/ubuntu/.cache/vhcell-unisave-reference-metadata-v1')
JOURNAL_CAP = 1048576
BODY_CAP, RECEIVED_CAP = 131072, 131073
AUTHOR_FILES = ('scripts/inspect_unisave_reference_metadata_v1.py',
    'tests/test_unisave_reference_metadata_v1.py', 'docs/UNISAVE_REFERENCE_METADATA_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_unisave_reference_metadata_root_v1.py'
SAVED_PRODUCER = 'code_history/review_unisave_reference_metadata_saved_v1.py'
APPROVALS = ('results/unisave_reference_metadata_root_review_v1.json',
    'results/unisave_reference_metadata_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/unisave_reference_metadata_saved_review_v1.json',
    'models/unisave_reference_metadata_draft_v1.json', 'models/unisave_reference_metadata_v1.json',
    *APPROVALS, RESULT, 'results/unisave_reference_metadata_preservation_v1.json')
FIXED_PINS = {POLICY: '716b978d81ed63cf501712a417f637bac7bc3b7d6261208054eeb6c8b540b89d'}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
LIMITS = {'CPU_seconds': 30, 'whole_wall_seconds': 60, 'request_wall_seconds': 15,
    'RSS_bytes': 268435456, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
REQUESTS = tuple({'accession': parent,
    'URL': 'https://rest.uniprot.org/unisave/'+parent+
        '?format=json&includeContent=false&download=false&uniqueSequences=false',
    'output': parent+'_history.json'} for parent in ('P60484', 'P23443'))
RAW_FILES = tuple(request['output'] for request in REQUESTS)
PRIVATE_FILES = (*RAW_FILES, 'inventory.json')
HEADERS = {'Accept': 'application/json', 'Accept-Encoding': 'identity'}
REQUIRED = frozenset(('accession', 'database', 'entryVersion', 'sequenceVersion', 'name',
    'firstRelease', 'lastRelease', 'firstReleaseDate', 'lastReleaseDate'))
OPTIONAL = frozenset(('deleted', 'deletedReason', 'replacingAcc', 'mergedTo'))
MONTHS = {name.lower(): i for i, name in enumerate(
    ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'), 1)}
TARGET = date(2017, 4, 12)


class AuditError(ValueError):
    """Stable error codes only; never include response text in diagnostics."""
    def __init__(self, code): self.code = code; super().__init__(code)


class ScopeError(AuditError): pass
class ResourceError(AuditError): pass


def need(condition, code, kind=AuditError):
    if not condition: raise kind(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''): checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes(), parse_constant=lambda value:
        (_ for _ in ()).throw(AuditError('JSON_NONFINITE')))


def release_date(value):
    need(type(value) is str, 'METADATA_DATE')
    match = re.fullmatch(r'(\d{2})-([A-Za-z]{3})-(\d{4})', value)
    need(match is not None and match[2].lower() in MONTHS, 'METADATA_DATE')
    try: return date(int(match[3]), MONTHS[match[2].lower()], int(match[1]))
    except ValueError: raise AuditError('METADATA_DATE') from None


def parse_history(raw, parent):
    """Validate every metadata row, retaining semantic hashes of all raw fields."""
    need(type(raw) is bytes and len(raw) <= BODY_CAP, 'BODY_TOO_LARGE')
    need(parent in ('P60484', 'P23443'), 'PARENT_WHITELIST')
    def pairs(items):
        value = {}
        for key, item in items:
            need(key not in value, 'JSON_DUPLICATE_KEY')
            need(key not in ('content', 'sequence'), 'UNEXPECTED_CONTENT', ScopeError)
            value[key] = item
        return value
    def bad_number(value): raise AuditError('JSON_NUMBER')
    try:
        payload = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
            parse_float=bad_number, parse_constant=bad_number)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise AuditError('JSON_FORMAT') from None
    need(type(payload) is dict and set(payload) == {'results'}, 'UNEXPECTED_FIELDS', ScopeError)
    rows = payload['results']; need(type(rows) is list, 'METADATA_RESULTS_TYPE')
    periods = []; versions = []
    for row in rows:
        need(type(row) is dict and not (set(row)-REQUIRED-OPTIONAL), 'UNEXPECTED_FIELDS', ScopeError)
        need(REQUIRED <= set(row), 'METADATA_REQUIRED_FIELDS')
        for field in REQUIRED-{'entryVersion', 'sequenceVersion'}:
            need(type(row[field]) is str and bool(row[field]), 'METADATA_FIELD_TYPE')
        need(row['accession'] == parent, 'PARENT_IDENTITY')
        for field in ('entryVersion', 'sequenceVersion'):
            need(type(row[field]) is int and 0 < row[field] <= 2147483647, 'METADATA_FIELD_TYPE')
        if 'deleted' in row: need(type(row['deleted']) is bool, 'METADATA_FIELD_TYPE')
        if 'deletedReason' in row: need(type(row['deletedReason']) is str, 'METADATA_FIELD_TYPE')
        for field in ('replacingAcc', 'mergedTo'):
            if field in row:
                need(type(row[field]) is list and all(type(item) is str and item for item in row[field]), 'METADATA_FIELD_TYPE')
        first, last = release_date(row['firstReleaseDate']), release_date(row['lastReleaseDate'])
        need(first <= last, 'METADATA_INTERVAL_ORDER')
        versions.append(row['entryVersion']); periods.append((first, last))
    need(len(versions) == len(set(versions)), 'DUPLICATE_ENTRY_VERSION')
    need(all(left > right for left, right in zip(versions, versions[1:])), 'ENTRY_VERSION_ORDER')
    candidates = [i for i, row in enumerate(rows)
        if row['database'] == 'Swiss-Prot' and periods[i][0] <= TARGET <= periods[i][1]]
    # UniSave hides its LATEST_RELEASE sentinel by rewriting the latest record's
    # last release to its first release. Do not extend that interval ourselves.
    uncertainty = bool(rows and periods[0][0] <= TARGET)
    candidate = None
    if len(candidates) > 1: status = 'ambiguous'
    elif uncertainty: status = 'unresolved_current_interval'
    elif not candidates: status = 'missing'
    else:
        index = candidates[0]; row = rows[index]
        if row.get('deleted', False) or row.get('mergedTo', []): status = 'unresolved_status_marker'
        else:
            status = 'unique_explicit_interval'
            candidate = {key: row[key] for key in ('entryVersion', 'sequenceVersion',
                'database', 'firstReleaseDate', 'lastReleaseDate')}
            candidate.update(row_index=index, record_sha256=contract_digest(row))
    return {'schema': 'unisave_reference_metadata_history_v1', 'accession': parent,
        'metadata_records': len(rows), 'metadata_record_array_sha256': contract_digest(rows),
        'entry_version_min': min(versions) if versions else None,
        'entry_version_max': max(versions) if versions else None,
        'explicit_interval_candidate_count': len(candidates),
        'current_interval_uncertainty': uncertainty, 'candidate_status': status, 'candidate': candidate}


def contracts():
    """Constant public descriptors only: no files, private data or network."""
    return {'schema': 'unisave_reference_metadata_contract_v1',
        'requests': [dict(item) for item in REQUESTS], 'request_headers': dict(HEADERS),
        'target_release': '2017_04', 'target_release_date': '2017-04-12',
        'paper_database_download_date': '2017-04-15',
        'target_is_candidate_snapshot_not_exact_paper_FASTA': True,
        'source_repository': 'https://github.com/ebi-uniprot/uniprot-rest-api',
        'source_commit': '8073ae7918cd1b6622b1f322fecb2ada553f4f1c',
        'source_paths': ['unisave-rest/src/main/java/org/uniprot/api/unisave/'+path for path in
            ('controller/UniSaveController.java', 'request/UniSaveRequest.java', 'model/UniSaveEntry.java',
             'service/impl/UniSaveServiceImpl.java', 'repository/domain/impl/EntryImpl.java')],
        'source_fixture': 'uniprotkb-common/src/test/java/org/uniprot/api/uniprotkb/common/service/uniprotkb/UniProtKBEntryVersionServiceTest.java',
        'manual_repository': 'https://github.com/ebi-uniprot/uniprot-manual',
        'manual_commit': '6019e47a4eb980796373fda7580875b59781606b',
        'release_note': 'release-notes/2017-04-12-release.md',
        'normal_top_keys': ['results'], 'required_row_keys': sorted(REQUIRED),
        'optional_row_keys': sorted(OPTIONAL), 'release_labels': 'literal opaque strings',
        'date_format': 'dd-MMM-yyyy; explicit case-insensitive English months',
        'history_order': 'strictly descending unique entryVersion; repeated sequenceVersion allowed',
        'history_endpoint_scope': 'unpaged returned entry infos; deleted/merged markers and future starts filtered by source service',
        'candidate_rule': 'unique explicit Swiss-Prot interval covering target date; latest-record uncertainty unresolved',
        'canonical_JSON': 'UTF8 ensure_ascii=False sort_keys=True compact separators allow_nan=False plus newline',
        'current_sentinel_rule': 'newest firstReleaseDate<=target implies unresolved current-interval uncertainty',
        'historical_entry_content_or_sequences_requested': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 163840, 'maximum_result_bytes': 8192,
        'independent_saved_review_maximum_bytes': 32768, 'result_path': RESULT,
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': JOURNAL_CAP},
        'accepted_response_bytes_each': BODY_CAP, 'received_retained_prefix_bytes_each': RECEIVED_CAP,
        'received_retained_total_bytes': 2*RECEIVED_CAP, 'limits': dict(LIMITS),
        'scope': 'Two fixed parent UniSave JSON histories; all metadata retained. Candidate coverage is distinct from metadata audit success. No entry content, sequence, FASTA, TXT, diff, redirect, retry, SQL, cell-isoform or exact paper-database identity claim.'}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT', 'FROZEN') and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))), 'PLAN_CONTRACT')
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


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url): return None


@contextmanager
def request_alarm(seconds):
    """Bound open plus every read together; socket timeout alone resets on reads."""
    need(seconds > 0, 'WHOLE_DEADLINE', ResourceError)
    def expired(signum, frame): raise TimeoutError()
    old_handler = signal.signal(signal.SIGALRM, expired)
    started = time.monotonic(); old_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, max(.000001, old_timer[0]-(time.monotonic()-started)), old_timer[1])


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
    return {'code': error.code} if isinstance(error, AuditError) else {'code': 'TRANSPORT_ERROR', 'exception_type': type(error).__name__}


def initial_request(item):
    return {**item, 'attempted': False, 'http_status': None, 'response_headers': {},
        'final_URL_sha256': None, 'final_URL_matches': None,
        'received_bytes': 0, 'raw_sha256': hashlib.sha256(b'').hexdigest(),
        'transport_complete': False, 'metadata_audit_passed': False, 'history': None, 'failure': None}


def fetch_parent(record, directory, opener, guard, remaining):
    request = urllib.request.Request(record['URL'], headers=HEADERS, method='GET')
    record['attempted'] = True; response = None
    with request_alarm(min(15.0, remaining())):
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
            record['history'] = parse_history((directory/record['output']).read_bytes(), record['accession'])
            record['metadata_audit_passed'] = True
        finally:
            if response is not None: response.close()


def inspect_parents(directory, opener, guard, remaining):
    records = [initial_request(item) for item in REQUESTS]; fatal = None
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
        inventory = {'schema': 'unisave_reference_metadata_inventory_v1',
            **{key: report[key] for key in ('protocol_sha256', 'metadata_contract_sha256',
                'input_sha256', 'approval_sha256', 'requests', 'metadata_audit_passed', 'candidate_coverage')},
            'failure': report['run_failure'], 'outputs': snapshot['files'],
            'historical_entry_content_requested': False}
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
        public = {key: report[key] for key in ('schema', 'protocol_sha256', 'metadata_contract_sha256',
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
    need(metadata_sha == plan['metadata_contract_sha256'], 'METADATA_CONTRACT')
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
    metadata_passed = all(record['metadata_audit_passed'] for record in records)
    if failed is None and not metadata_passed: failed = {'code': 'ONE_OR_MORE_PARENT_AUDITS_FAILED'}
    coverage = {record['accession']: record['history']['candidate_status'] if record['history'] else 'not_audited' for record in records}
    report = {'schema': 'unisave_reference_metadata_result_v1', 'passed': failed is None and metadata_passed,
        'failure': failed, 'run_failure': failed, 'final_check_failure': None,
        'protocol_sha256': expected_sha, 'metadata_contract_sha256': metadata_sha,
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'requests': records, 'metadata_audit_passed': metadata_passed, 'candidate_coverage': coverage,
        'both_explicit_historical_candidates_found': all(value == 'unique_explicit_interval' for value in coverage.values()),
        'private_journal': None, 'resources_before': before,
        'actual_HTTP_requests': sum(record['attempted'] for record in records),
        'received_retained_total_bytes': sum(record['received_bytes'] for record in records),
        'redirects_followed': 0, 'retries': 0, 'historical_entry_content_requested': False,
        'historical_annotation_or_sequence_identity_validated': False,
        'paper_search_database_identity_validated': False, 'source_cell_isoform_usage_inferred': False,
        'elapsed_seconds': time.monotonic()-started, 'all_public_pins_unchanged_after': False}
    try:
        authenticate(plan); verify_approvals(plan); report['all_public_pins_unchanged_after'] = True
    except Exception as error: report.update(passed=False, failure=failure(error), run_failure=failure(error))
    finish_private(PRIVATE, report)
    write_public(ROOT/RESULT, report, lambda pending:
        (authenticate(plan), verify_approvals(plan), guard(), resources(plan, extra=pending)))
    print(json.dumps({'passed': report['passed'], 'result_sha256': digest(ROOT/RESULT),
        'candidate_coverage': coverage, 'actual_HTTP_requests': report['actual_HTTP_requests']}))
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(0 if run(ROOT/arguments.run, arguments.sha256) else 1)
