"""One checksum-gated PMC object, with frozen bounded lexical XLSX exploration."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'hipsc_turnover_table_v1'
POLICY = 'results/resource_budget_phase_v85.json'
PROVENANCE = 'results/hipsc_canonical_source_metadata_v1.json'
HELPER = 'scripts/inspect_hipsc_workbooks_v1.py'
INDEPENDENT_HELPER = 'code_history/review_hipsc_workbooks_saved_v1.py'
FIXED_PINS = {
    POLICY: 'ddbd86bd71b8586d50afd927299944c72443e6cdfe592c27c59cae2e54cdd3df',
    PROVENANCE: '4e05e0057700c3a23087e7cbf11f13cb0e1701c279bb7efb413e727c65d67db5',
    HELPER: 'f1636617676592067b50ee98e11fdc55631ed5b10621906a4b5fd888a78146d3',
    INDEPENDENT_HELPER: 'ff2ef3f8f1dcab10b4cdb8d9a136ee254ebb0bd3d85460fecced3a2221d90ba0'}
AUTHOR_FILES = ('scripts/inspect_hipsc_turnover_table_v1.py', 'tests/test_hipsc_turnover_table_v1.py',
    'docs/HIPSC_TURNOVER_TABLE_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_hipsc_turnover_table_root_v1.py'
SAVED_PRODUCER = 'code_history/review_hipsc_turnover_table_saved_v1.py'
RESULT = 'results/hipsc_turnover_table_v1.json'
APPROVALS = ('results/hipsc_turnover_table_root_review_v1.json', 'results/hipsc_turnover_table_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, 'models/hipsc_turnover_table_draft_v1.json',
    'models/hipsc_turnover_table_v1.json', *APPROVALS, RESULT,
    'results/hipsc_turnover_table_saved_review_v1.json', 'results/hipsc_turnover_table_preservation_v1.json')
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
PRIVATE = Path('/home/ubuntu/.cache/vhcell-hipsc-turnover-table-v1')
PRIVATE_NAMES = ('object_mmc5.xlsx', 'exploration.json', 'inventory.json')
OBJECT = {'name': 'object_mmc5.xlsx', 'url': 'https://pmc-oa-opendata.s3.amazonaws.com/PMC12296481.1/mmc5.xlsx',
    'expected_bytes': 275449, 'expected_md5': '933030bc0856a9398169c3e5f3682014'}
PUBLIC_CAP, RESULT_CAP, PRIVATE_CAP = 163840, 49152, 2097152
EXPLORATION_CAP, INVENTORY_CAP = 1048576, 65536
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 120, 'request_wall_seconds': 20,
    'RSS_bytes': 536870912, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
MIMES = ('binary/octet-stream', 'application/octet-stream', 'application/zip',
         'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


class GateError(ValueError):
    pass


def require(condition, code):
    if not condition: raise GateError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path, algorithm='sha256'):
    checksum = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''): checksum.update(block)
    return checksum.hexdigest()


def read(path):
    def pairs(rows):
        answer = {}
        for key, value in rows:
            require(key not in answer, 'DUPLICATE_JSON_KEY'); answer[key] = value
        return answer
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(GateError('NONFINITE_JSON')))


def failure(code, error):
    raw = str(error).encode('utf-8', errors='replace')
    return {'code': code, 'exception_type': type(error).__name__, 'message': raw[:256].decode('utf-8', errors='ignore'),
            'message_sha256': hashlib.sha256(raw).hexdigest(), 'message_truncated': len(raw)>256}


def load_helper():
    """Only pure explicit-argument calls; the frozen module's globals are untouched."""
    path = (ROOT/HELPER).resolve()
    require(path == ROOT/HELPER and digest(path) == FIXED_PINS[HELPER], 'HELD_HELPER_PIN')
    return runpy.run_path(str(path), run_name='held_hipsc_lexical_helper')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl): return None


@contextmanager
def request_deadline():
    def expired(signum, frame): raise TimeoutError('REQUEST_WALL_LIMIT')
    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, expired)
    timer = signal.setitimer(signal.ITIMER_REAL, 20)
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if timer[0] > 0: signal.setitimer(signal.ITIMER_REAL, *timer)


def capture_object(specification, path, *, opener=None, guard=lambda: None):
    """Exactly one request. Retain even rejected response prefixes, never retry."""
    path = Path(path); response = None
    descriptor = {key: specification[key] for key in ('name', 'url', 'expected_bytes')}
    report = {**descriptor, 'request_attempted': False, 'passed': False, 'failure': None,
        'status': None, 'final_url': None, 'headers': {}, 'received_bytes': 0,
        'EOF_observed': False, 'stop_further_requests': False}
    opener = opener or urllib.request.build_opener(NoRedirect()).open
    handle = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        with os.fdopen(handle, 'wb') as stream, request_deadline():
            try:
                report['request_attempted'] = True
                request = urllib.request.Request(descriptor['url'], headers={'Accept-Encoding': 'identity'})
                try: response = opener(request, timeout=20)
                except urllib.error.HTTPError as error: response = error
                report['status'] = getattr(response, 'status', getattr(response, 'code', None))
                final_url = response.geturl(); report['final_url'] = final_url[:2048]
                report['final_url_matches'] = final_url == descriptor['url']
                report['overlong_headers'] = []
                for name in ('content-length', 'content-type', 'content-encoding', 'location'):
                    values = [str(value) for key, value in response.headers.items() if key.lower() == name]
                    report['headers'][name] = [value.encode()[:256].decode('utf-8', errors='ignore') for value in values[:8]]
                    if len(values)>8 or any(len(value.encode())>256 for value in values): report['overlong_headers'].append(name)
                while report['received_bytes'] < descriptor['expected_bytes']+1:
                    guard(); amount = min(65536, descriptor['expected_bytes']+1-report['received_bytes'])
                    problem = None
                    try: block = response.read(amount)
                    except http.client.IncompleteRead as error: block, problem = error.partial, error
                    require(type(block) is bytes and len(block) <= amount, 'INVALID_RESPONSE_CHUNK')
                    if not block:
                        if problem: raise problem
                        report['EOF_observed'] = True; break
                    if stream.write(block) != len(block): raise OSError('SHORT_RAW_WRITE')
                    report['received_bytes'] += len(block)
                    if problem: raise problem
                stream.flush(); os.fsync(stream.fileno())
            finally:
                if response is not None:
                    primary_failed = __import__('sys').exc_info()[0] is not None
                    try: response.close()
                    except Exception:
                        if not primary_failed: raise
        require(report['status'] == 200 and report.get('final_url_matches') is True, 'HTTP_STATUS_OR_URL')
        require(not report['overlong_headers'], 'HEADER_CAP')
        for name in ('content-length', 'content-type', 'content-encoding'):
            require(len(report['headers'][name]) <= 1, 'DUPLICATE_HEADER')
        length = report['headers']['content-length']
        require(not length or length[0].isascii() and length[0].isdigit()
            and int(length[0]) == descriptor['expected_bytes'], 'CONTENT_LENGTH')
        representation = report['headers']['content-encoding']
        require(not representation or representation[0].strip().lower() == 'identity', 'CONTENT_ENCODING')
        kind = report['headers']['content-type']
        require(not kind or kind[0].split(';')[0].strip().lower() in MIMES, 'CONTENT_TYPE')
        require(report['received_bytes'] == descriptor['expected_bytes'] and report['EOF_observed'], 'RESPONSE_SIZE')
        report['passed'] = True
    except Exception as error:
        report.update(passed=False, failure=failure(str(error) if isinstance(error, GateError) else 'TRANSPORT_OR_WRITE', error))
    finally:
        report.update(received_bytes=path.stat().st_size, sha256=digest(path))
    return report


def inspect_object(directory, *, specification=OBJECT, opener=None, explorer=None, guard=lambda: None):
    report = {'passed': False, 'failure': None, 'capture': None, 'source_checksum': None, 'preview': None}
    try:
        path = Path(directory)/specification['name']
        report['capture'] = capture_object(specification, path, opener=opener, guard=guard)
        require(report['capture']['passed'] is True, 'CAPTURE_NOT_ACCEPTED')
        observed = digest(path, 'md5')
        report['source_checksum'] = {'expected_md5': specification['expected_md5'], 'observed_md5': observed,
                                     'matched': observed == specification['expected_md5']}
        require(report['source_checksum']['matched'], 'SOURCE_CHECKSUM')
        guard()
        parser = explorer or load_helper()['explore_workbook']
        report['preview'] = parser(path.read_bytes(), expansion_budget={'remaining': 67108864})
        guard(); report['passed'] = True
    except Exception as error:
        report.update(passed=False, failure=failure(str(error) if isinstance(error, GateError) else 'WORKBOOK_EXPLORATION', error))
    return report


def contracts():
    return {'schema': 'hipsc_turnover_table_contract_v1', 'object': OBJECT,
        'provenance_path': PROVENANCE, 'provenance_sha256': FIXED_PINS[PROVENANCE],
        'held_author_helper_sha256': FIXED_PINS[HELPER], 'held_independent_helper_sha256': FIXED_PINS[INDEPENDENT_HELPER],
        'source_checksum_algorithm': 'MD5', 'source_checksum_required_before_XML': True,
        'MIME_allowlist': list(MIMES), 'maximum_requests': 1, 'redirects_retries_fallbacks': 0,
        'preview': {'stored_rows_per_sheet': 8, 'columns': 'A:P', 'sheets_per_book': 16,
            'cells_per_book': 256, 'UTF8_value_bytes_per_book': 4096, 'UTF8_bytes_per_cell': 512},
        'ZIP_expansion_bytes': 67108864, 'calibration_exploration': True, 'heldout_claim': False,
        'formulas_evaluated': False, 'numeric_cell_values_cast': False, 'table_identity_assigned_by_parser': False,
        'new_model_LP_ODE_fit_or_MCF10A_transfer': False, 'previous_EBI_objects_reused': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': PUBLIC_CAP, 'maximum_result_bytes': RESULT_CAP,
        'independent_saved_review_maximum_bytes': 32768, 'result_path': RESULT, 'limits': LIMITS,
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': PRIVATE_CAP},
        'maximum_exploration_bytes': EXPLORATION_CAP, 'maximum_inventory_bytes': INVENTORY_CAP,
        'maximum_requests': 1, 'new_model_LP_ODE_calls': 0}


def require_plan(plan, frozen=True):
    require(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT', 'FROZEN') and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and isinstance(plan.get('metadata_contract_sha256'), str) and len(plan['metadata_contract_sha256']) == 64, 'PLAN')
    if frozen: require(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def authenticate(plan):
    require(all(plan['input_sha256'].get(name) == value for name, value in FIXED_PINS.items()), 'FIXED_PINS')
    for name, checksum in plan['input_sha256'].items():
        path = ROOT/name
        require(path.is_file() and not path.is_symlink() and digest(path) == checksum, 'INPUT_PIN')
    provenance = read(ROOT/PROVENANCE)
    candidates = [row for row in provenance['supplements'] if row['href'] == 'mmc5.xlsx']
    require(provenance['article']['pmcid'] == 'PMC12296481' and provenance['article']['pmc_version'] == 1
        and len(candidates) == 1 and candidates[0]['bytes'] == OBJECT['expected_bytes']
        and candidates[0]['md5'] == OBJECT['expected_md5']
        and provenance['head_observation']['url_prefix']+'mmc5.xlsx' == OBJECT['url'], 'CANONICAL_OBJECT_PROVENANCE')


def verify_approvals(plan):
    for name, checksum in plan['approval_sha256'].items():
        require(digest(ROOT/name) == checksum and read(ROOT/name).get('passed') is True, 'APPROVAL')


def private_stat(directory):
    directory = Path(directory)
    if not directory.exists():
        require(not directory.is_symlink(), 'PRIVATE_ALIAS'); return 0
    require(directory.is_dir() and not directory.is_symlink() and directory.resolve() == directory
        and directory.stat().st_mode & 0o777 == 0o700, 'PRIVATE_DIRECTORY')
    logical = allocated = 0
    for path in directory.iterdir():
        state = path.lstat()
        require(path.name in PRIVATE_NAMES and path.is_file() and not path.is_symlink() and state.st_nlink == 1
            and state.st_uid == os.getuid() and state.st_mode & 0o777 == 0o600, 'PRIVATE_FILE')
        logical += state.st_size; allocated += state.st_blocks*512
    require(logical <= PRIVATE_CAP and allocated+directory.stat().st_blocks*512 <= PRIVATE_CAP, 'PRIVATE_CAP')
    return logical


def private_snapshot(directory):
    total = private_stat(directory)
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)} for path in sorted(Path(directory).iterdir())}
    return {'path': str(directory), 'files': files, 'logical_bytes': total,
        'allocated_bytes': sum(path.stat().st_blocks*512 for path in Path(directory).iterdir())}


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    phase = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = PUBLIC_CAP-phase+sum(row['remaining_bytes'] for name, row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    private = private_stat(PRIVATE); future_private = max(0, sum(policy['new_private_caches'].values())-private)
    free = shutil.disk_usage(ROOT).free
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    require(0 <= phase <= PUBLIC_CAP and project+future < policy['maximum_project_path_visible_bytes']
        and free-extra-future-future_private >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < 60, 'RESOURCES')
    return {'phase_bytes': phase, 'project_bytes': project, 'free_bytes': free,
        'MemAvailable_bytes': memory, 'private_bytes': private,
        'remaining_public_reserve_bytes': future, 'remaining_private_reserve_bytes': future_private}


def write_private(path, payload, cap):
    path = Path(path)
    require(len(payload) <= cap and path.parent.resolve() == path.parent, 'OUTPUT_CAP_OR_ALIAS')
    handle = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(handle, 'wb') as stream:
        if stream.write(payload) != len(payload): raise OSError('SHORT_OUTPUT_WRITE')
        stream.flush(); os.fsync(stream.fileno())
    return {'bytes': len(payload), 'sha256': digest(path)}


def finish_inventory(directory, report, plan, protocol_sha):
    report['inventory_finalized'] = False
    try:
        inventory = {'schema': 'hipsc_turnover_table_inventory_v1', 'protocol_sha256': protocol_sha,
            'input_sha256': plan['input_sha256'], 'metadata_contract_sha256': plan['metadata_contract_sha256'],
            'capture': report.get('capture'), 'source_checksum': report.get('source_checksum'),
            'exploration_file': report.get('exploration_file'), 'exploration_file_failure': report.get('exploration_file_failure'),
            'passed': report['passed'], 'failure': report.get('failure')}
        write_private(Path(directory)/'inventory.json', encoded(inventory), INVENTORY_CAP)
        report['inventory_finalized'] = True
    except Exception as error:
        report.update(passed=False, private_inventory_failure=failure('INVENTORY_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'INVENTORY_FAILURE'}
    try: report['private_journal'] = private_snapshot(directory)
    except Exception as error:
        report.update(passed=False, private_journal=None, private_snapshot_failure=failure('SNAPSHOT_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'SNAPSHOT_FAILURE'}


def bounded_result(report):
    payload = encoded(report)
    if len(payload) <= RESULT_CAP: return report
    keys = ('schema', 'protocol_sha256', 'metadata_contract_sha256', 'input_sha256', 'approval_sha256', 'capture',
        'source_checksum', 'exploration_file', 'exploration_file_failure', 'inventory_finalized', 'private_journal',
        'private_inventory_failure', 'private_snapshot_failure', 'final_check_failure', 'all_input_pins_unchanged_after')
    reduced = {key: report[key] for key in keys if key in report}
    reduced.update(passed=False, failure={'code': 'RESULT_CAP'}, preview=None, previews_exported=False,
        full_candidate_bytes=len(payload), full_candidate_sha256=hashlib.sha256(payload).hexdigest(),
        calibration_exploration=True, heldout_claim=False)
    require(len(encoded(reduced)) <= RESULT_CAP, 'BOUNDED_RESULT_CAP')
    return reduced


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    require(digest(protocol) == expected_sha, 'PROTOCOL_SHA')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    require(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'CONTRACT_SHA')
    require(not PRIVATE.exists() and not PRIVATE.is_symlink() and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'FRESH_STAGE')
    before = resources(plan, prelaunch=True); PRIVATE.mkdir(mode=0o700)
    report = {'schema': 'hipsc_turnover_table_result_v1', 'passed': False, 'failure': None,
        'protocol_sha256': expected_sha, 'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'metadata_contract_sha256': plan['metadata_contract_sha256'], 'capture': None, 'source_checksum': None, 'preview': None,
        'all_input_pins_unchanged_after': False, 'resources_before': before,
        'calibration_exploration': True, 'heldout_claim': False, 'formulas_evaluated': False,
        'numeric_cell_values_cast': False, 'table_identity_assigned_by_parser': False,
        'new_model_LP_ODE_fit_or_MCF10A_transfer': False, 'previous_EBI_objects_reused': False}
    last_check = [0.]
    def guard():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        require(time.monotonic()-started < 120 and usage.ru_utime+usage.ru_stime < 60
            and usage.ru_maxrss*1024 <= 536870912, 'RUNTIME_LIMIT')
        if time.monotonic()-last_check[0] >= 1:
            resources(plan); last_check[0] = time.monotonic()
    report.update(inspect_object(PRIVATE, guard=guard))
    exploration = {'schema': 'hipsc_turnover_table_exploration_v1', 'protocol_sha256': expected_sha,
        'metadata_contract_sha256': plan['metadata_contract_sha256'],
        **{key: report[key] for key in ('passed', 'failure', 'capture', 'source_checksum', 'preview')}}
    try: report['exploration_file'] = write_private(PRIVATE/'exploration.json', encoded(exploration), EXPLORATION_CAP)
    except Exception as error:
        report.update(passed=False, exploration_file_failure=failure('EXPLORATION_WRITE_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'EXPLORATION_WRITE_FAILURE'}
    finish_inventory(PRIVATE, report, plan, expected_sha)
    try:
        authenticate(plan); verify_approvals(plan)
        require(digest(protocol) == expected_sha, 'PROTOCOL_CHANGED')
        report['all_input_pins_unchanged_after'] = True
        guard(); report['resources_after'] = resources(plan, extra=len(encoded(report)))
    except Exception as error:
        report.update(passed=False, final_check_failure=failure('FINAL_CHECK_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'FINAL_CHECK_FAILURE'}
    report['elapsed_seconds'] = time.monotonic()-started
    report = bounded_result(report)
    require(sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+len(encoded(report)) <= PUBLIC_CAP,
            'HARD_PUBLIC_PHASE_CAP')
    write_private(ROOT/RESULT, encoded(report), RESULT_CAP)
    print(json.dumps({'passed': report['passed'], 'result_sha256': digest(ROOT/RESULT)}))
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(0 if run(ROOT/arguments.run, arguments.sha256) else 1)
