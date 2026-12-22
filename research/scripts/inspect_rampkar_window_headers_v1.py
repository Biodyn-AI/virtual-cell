"""One Git-object-authenticated workbook; bounded lexical preview only."""
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import sys
import tempfile
import time
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'rampkar_window_headers_v1'
POLICY = 'results/resource_budget_phase_v90.json'
CAPTURE = 'scripts/inspect_hipsc_turnover_table_v1.py'
PARSER = 'scripts/inspect_hipsc_workbooks_v1.py'
INDEPENDENT = 'code_history/review_hipsc_workbooks_saved_v2.py'
FIXED = {POLICY: 'ffa82f7db272331d9f0c2a11c76839de8645633890bec4c4e795171b763dbdea',
    CAPTURE: 'c928aeca9dd03e2460fa67aa3dfeef07d1a503d22a3c90ab678308d85212cae9',
    PARSER: 'f1636617676592067b50ee98e11fdc55631ed5b10621906a4b5fd888a78146d3',
    INDEPENDENT: '19870f27a31cc509e49ecf39f89997b3ac61828605a0c2ae7bc8ddc6e7a60de3'}
AUTHOR_FILES = ('scripts/inspect_rampkar_window_headers_v1.py', 'docs/RAMPKAR_WINDOW_HEADERS_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_rampkar_window_headers_root_v1.py'
SAVED_PRODUCER = 'code_history/review_rampkar_window_headers_saved_v1.py'
RESULT = 'results/rampkar_window_headers_v1.json'
APPROVALS = ('results/rampkar_window_headers_root_review_v1.json', 'results/rampkar_window_headers_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, 'models/rampkar_window_headers_draft_v1.json',
    'models/rampkar_window_headers_v1.json', *APPROVALS, RESULT,
    'results/rampkar_window_headers_saved_review_v1.json', 'results/rampkar_window_headers_preservation_v1.json')
INPUTS = (*FIXED, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
PRIVATE = Path('/home/ubuntu/.cache/vhcell-rampkar-window-headers-v1')
OBJECT = {'name': 'window_stats.xlsx', 'url': 'https://raw.githubusercontent.com/Albeck-Lab/RAMPKAR/a1018014620040e5906c3aa3c72f54e5a6f316cf/Figure_code/stats/ct_window_stats_RAMPKAR2_PERCEVAL_win0_2_1_5hr.xlsx',
    'expected_bytes': 858766, 'expected_git_blob_sha1': 'c9d9d1173dd6d911ea47c85b14d270647bc11bf9'}
PUBLIC_CAP, PRIVATE_CAP, RESULT_CAP = 163840, 2097152, 49152
EXPLORATION_CAP, INVENTORY_CAP = 1048576, 65536
LIMITS = {'CPU_seconds': 60, 'whole_wall_seconds': 120, 'request_wall_seconds': 20, 'RSS_bytes': 536870912,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}


def need(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    def pairs(items):
        answer = {}
        for key, value in items:
            need(key not in answer, 'DUPLICATE_JSON_KEY'); answer[key] = value
        return answer
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def failure(code, error):
    raw = str(error).encode('utf-8', errors='replace')
    return {'code': code, 'message': raw[:256].decode('utf-8', errors='ignore'),
        'message_sha256': hashlib.sha256(raw).hexdigest()}


def held(name):
    path = ROOT/name
    need(path.resolve() == path and not path.is_symlink() and digest(path) == FIXED[name], 'HELD_HELPER_PIN')
    return runpy.run_path(str(path), run_name='rampkar_explicit_argument_helper')


def inspect_object(directory, *, specification=OBJECT, opener=None, explorer=None, guard=lambda: None):
    report = {'passed': False, 'failure': None, 'capture': None, 'source_identity': None, 'preview': None}
    try:
        path = Path(directory)/specification['name']
        report['capture'] = held(CAPTURE)['capture_object'](specification, path, opener=opener, guard=guard)
        need(report['capture']['passed'] is True, 'CAPTURE_NOT_ACCEPTED')
        payload = path.read_bytes()
        need(len(payload) == specification['expected_bytes'] and hashlib.sha256(payload).hexdigest() == report['capture']['sha256'], 'CAPTURE_RAM_BINDING')
        observed = hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()
        report['source_identity'] = {'algorithm': 'git-blob-sha1', 'expected': specification['expected_git_blob_sha1'],
            'observed': observed, 'matched': observed == specification['expected_git_blob_sha1']}
        need(report['source_identity']['matched'], 'GIT_BLOB_IDENTITY')
        guard()
        parser = explorer or held(PARSER)['explore_workbook']
        report['preview'] = parser(payload, expansion_budget={'remaining': 67108864})
        guard(); report['passed'] = True
    except Exception as error:
        report.update(passed=False, failure=failure('OBJECT_NOT_ACCEPTED', error))
    return report


def contracts():
    return {'schema': PHASE+'_contract', 'object': OBJECT, 'source_commit': 'a1018014620040e5906c3aa3c72f54e5a6f316cf',
        'tree_metadata_url': 'https://api.github.com/repos/Albeck-Lab/RAMPKAR/git/trees/a1018014620040e5906c3aa3c72f54e5a6f316cf?recursive=1',
        'preprint_DOI': '10.64898/2026.05.13.723899', 'preprint_version': 2, 'experiment_cohort_year': 2025,
        'source_license_unverified': True, 'maximum_requests': 1, 'redirects_retries_fallbacks': 0,
        'Git_blob_identity_before_XML': True, 'held_helpers': {name: FIXED[name] for name in (CAPTURE, PARSER, INDEPENDENT)},
        'preview': {'stored_rows_per_sheet': 8, 'columns': 'A:P', 'cells_per_book': 256, 'UTF8_value_bytes_per_book': 4096},
        'calibration_exploration': True, 'numeric_cell_values_cast': False, 'biological_adoption': False,
        'curve_analysis_or_observer_calibration': False, 'heldout_claim': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': PUBLIC_CAP, 'maximum_result_bytes': RESULT_CAP,
        'independent_saved_review_maximum_bytes': 32768, 'result_path': RESULT, 'limits': LIMITS,
        'private_journal': {'path': str(PRIVATE), 'maximum_bytes': PRIVATE_CAP},
        'maximum_exploration_bytes': EXPLORATION_CAP, 'maximum_inventory_bytes': INVENTORY_CAP, 'maximum_requests': 1}


def require_plan(plan, frozen=True):
    need(all(plan.get(key) == value for key, value in profile_contract().items()) and plan.get('status') in ('DRAFT', 'FROZEN')
        and plan.get('phase_files') == list(PHASE_FILES) and set(plan.get('input_sha256', {})) == set(INPUTS)
        and isinstance(plan.get('metadata_contract_sha256'), str) and len(plan['metadata_contract_sha256']) == 64, 'PLAN')
    if frozen: need(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def authenticate(plan):
    need(all(plan['input_sha256'].get(name) == value for name, value in FIXED.items()), 'FIXED_PINS')
    for name, checksum in plan['input_sha256'].items():
        path = ROOT/name
        need(path.is_file() and not path.is_symlink() and path.resolve() == path and digest(path) == checksum, 'INPUT_PIN')


def verify_approvals(plan):
    for name, checksum in plan['approval_sha256'].items():
        need(digest(ROOT/name) == checksum and read(ROOT/name).get('passed') is True, 'APPROVAL')


def private_stat(directory):
    directory = Path(directory)
    if not directory.exists():
        need(not directory.is_symlink(), 'PRIVATE_ALIAS'); return 0
    state = directory.stat()
    need(directory.is_dir() and not directory.is_symlink() and directory.resolve() == directory
        and state.st_uid == os.getuid() and state.st_mode & 0o777 == 0o700, 'PRIVATE_DIRECTORY')
    caps = {OBJECT['name']: OBJECT['expected_bytes']+1, 'exploration.json': EXPLORATION_CAP, 'inventory.json': INVENTORY_CAP}
    logical = allocated = 0
    for path in directory.iterdir():
        info = path.lstat()
        need(path.name in caps and path.is_file() and not path.is_symlink() and info.st_uid == os.getuid()
            and info.st_nlink == 1 and info.st_mode & 0o777 == 0o600 and info.st_size <= caps[path.name], 'PRIVATE_FILE')
        logical += info.st_size; allocated += info.st_blocks*512
    need(max(logical, allocated+state.st_blocks*512) <= PRIVATE_CAP, 'PRIVATE_CAP')
    return logical


def private_snapshot(directory):
    logical = private_stat(directory)
    return {'path': str(directory), 'files': {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)}
        for path in sorted(Path(directory).iterdir())}, 'logical_bytes': logical,
        'allocated_bytes': sum(path.stat().st_blocks*512 for path in Path(directory).iterdir())}


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    phase = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = PUBLIC_CAP-phase+sum(row['remaining_bytes'] for name, row in policy['open_phases'].items() if name != PHASE)+policy['reserved_future_output_bytes']
    remaining_private = max(0, sum(policy['new_private_caches'].values())-private_stat(PRIVATE))
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(0 <= phase <= PUBLIC_CAP and project+future < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-remaining_private >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < 60, 'RESOURCES')
    return {'phase_bytes': phase, 'private_bytes': private_stat(PRIVATE), 'MemAvailable_bytes': memory}


def write_private(path, payload, cap):
    path = Path(path); need(len(payload) <= cap and path.parent.resolve() == path.parent, 'OUTPUT_CAP_OR_ALIAS')
    descriptor = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        if stream.write(payload) != len(payload): raise OSError('SHORT_OUTPUT_WRITE')
        stream.flush(); os.fsync(stream.fileno())
    return {'bytes': len(payload), 'sha256': digest(path)}


def finish_inventory(directory, report, plan, protocol_sha, writer=None):
    report['inventory_finalized'] = False
    try:
        inventory = {'schema': PHASE+'_inventory', 'protocol_sha256': protocol_sha, 'plan_inputs': plan.get('input_sha256', {}),
            **{key: report.get(key) for key in ('passed', 'failure', 'capture', 'source_identity', 'exploration_file')}}
        (writer or write_private)(Path(directory)/'inventory.json', encoded(inventory), INVENTORY_CAP)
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
    reduced = {key: value for key, value in report.items() if key != 'preview'}
    reduced.update(passed=False, failure={'code': 'RESULT_CAP'}, preview=None,
        full_candidate_bytes=len(payload), full_candidate_sha256=hashlib.sha256(payload).hexdigest())
    # Preserve wide rejected headers privately; escaping can exceed the public cap.
    if len(encoded(reduced)) > RESULT_CAP and isinstance(reduced.get('capture'), dict):
        capture = reduced['capture']; headers = capture['headers']
        reduced['capture'] = {**capture, 'headers': None}
        reduced.update(public_capture_headers_omitted=True, capture_headers_sha256=contract_digest(headers),
            capture_headers_bytes=len(encoded(headers)))
    need(len(encoded(reduced)) <= RESULT_CAP, 'BOUNDED_RESULT_CAP')
    return reduced


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    need(digest(protocol) == expected_sha, 'PROTOCOL_SHA')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    need(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'CONTRACT_SHA')
    need(not PRIVATE.exists() and not PRIVATE.is_symlink() and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(), 'FRESH_STAGE')
    before = resources(plan, prelaunch=True); PRIVATE.mkdir(mode=0o700); checked = [0.]
    def guard():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        need(time.monotonic()-started < 120 and usage.ru_utime+usage.ru_stime < 60 and usage.ru_maxrss*1024 <= 536870912, 'RUNTIME_LIMIT')
        if time.monotonic()-checked[0] >= 1: resources(plan); checked[0] = time.monotonic()
    report = {'schema': PHASE+'_result', 'protocol_sha256': expected_sha, 'input_sha256': plan['input_sha256'],
        'approval_sha256': plan['approval_sha256'], 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'resources_before': before, 'all_input_pins_unchanged_after': False, 'biological_adoption': False,
        'numeric_cell_values_cast': False, 'curve_analysis_or_observer_calibration': False, 'heldout_claim': False}
    report.update(inspect_object(PRIVATE, guard=guard))
    try:
        report['exploration_file'] = write_private(PRIVATE/'exploration.json', encoded(report), EXPLORATION_CAP)
    except Exception as error:
        report.update(passed=False, exploration_file_failure=failure('EXPLORATION_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'EXPLORATION_FAILURE'}
    finish_inventory(PRIVATE, report, plan, expected_sha)
    try:
        authenticate(plan); verify_approvals(plan); need(digest(protocol) == expected_sha, 'PROTOCOL_CHANGED')
        report['all_input_pins_unchanged_after'] = True; guard()
        report['resources_after'] = resources(plan, extra=len(encoded(report)))
    except Exception as error:
        report.update(passed=False, final_check_failure=failure('FINAL_CHECK_FAILURE', error))
        report['failure'] = report.get('failure') or {'code': 'FINAL_CHECK_FAILURE'}
    report['elapsed_seconds'] = time.monotonic()-started
    report = bounded_result(report)
    need(sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+len(encoded(report)) <= PUBLIC_CAP, 'HARD_PUBLIC_CAP')
    write_private(ROOT/RESULT, encoded(report), RESULT_CAP)
    print(json.dumps({'passed': report['passed'], 'result_sha256': digest(ROOT/RESULT)}))


class Manufactured(unittest.TestCase):
    class Reply:
        status = 200

        def __init__(self, payload, url):
            self.payload, self.url, self.offset = payload, url, 0
            self.headers = {'Content-Type': 'binary/octet-stream', 'Content-Length': str(len(payload))}

        def geturl(self): return self.url

        def read(self, amount):
            block = self.payload[self.offset:self.offset+amount]
            self.offset += len(block)
            return block

        def close(self): pass

    @staticmethod
    def book():
        ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
        rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
        parts = {
            '[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
            'xl/workbook.xml': '<workbook xmlns="'+ns+'" xmlns:r="'+rel+'"><sheets><sheet name="Fixture" sheetId="1" r:id="s1"/></sheets></workbook>',
            'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="s1" Type="'+rel+'/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
            'xl/worksheets/sheet1.xml': '<worksheet xmlns="'+ns+'"><sheetData><row r="20"><c r="A20"><v>001.250</v></c></row></sheetData></worksheet>'}
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w') as package:
            for name, text in parts.items(): package.writestr(name, text)
        return output.getvalue()

    @staticmethod
    def specification(payload):
        return {'name': 'window_stats.xlsx', 'url': 'https://fixture.invalid/window.xlsx',
            'expected_bytes': len(payload),
            'expected_git_blob_sha1': hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()}

    def opener(self, payload, specification, calls):
        def open_fixture(request, timeout):
            calls.append(request.full_url)
            self.assertEqual(timeout, 20)
            return self.Reply(payload, specification['url'])
        return open_fixture

    def test_held_helpers_and_git_identity_preserve_lexical_value(self):
        payload = self.book(); specification = self.specification(payload); calls = []
        with tempfile.TemporaryDirectory() as name:
            report = inspect_object(Path(name), specification=specification,
                opener=self.opener(payload, specification, calls))
            self.assertTrue(report['passed'])
            self.assertTrue(report['source_identity']['matched'])
            cell = report['preview']['sheets'][0]['preview_rows'][0]['cells'][0]
            self.assertEqual(cell['value']['value'], '001.250')
            self.assertEqual((Path(name)/specification['name']).read_bytes(), payload)
        self.assertEqual(calls, [specification['url']])

    def test_wrong_git_object_cannot_call_parser_or_discard_raw(self):
        payload = b'abc'; specification = {**self.specification(payload), 'expected_git_blob_sha1': '0'*40}
        calls = []
        def forbidden(*args, **kwargs): self.fail('unverified object reached XML parser')
        with tempfile.TemporaryDirectory() as name:
            report = inspect_object(Path(name), specification=specification,
                opener=self.opener(payload, specification, calls), explorer=forbidden)
            self.assertFalse(report['passed']); self.assertIsNone(report['preview'])
            self.assertFalse(report['source_identity']['matched'])
            self.assertEqual((Path(name)/specification['name']).read_bytes(), payload)
        self.assertEqual(calls, [specification['url']])

    def test_sentinel_partial_inventory_and_false_public_cap_are_retained(self):
        payload = b'abc'; specification = self.specification(payload)
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name).resolve(); directory.chmod(0o700)
            report = inspect_object(directory, specification=specification,
                opener=self.opener(b'abcEXCESS', specification, []))
            self.assertFalse(report['passed'])
            self.assertEqual((directory/specification['name']).read_bytes(), b'abcE')
            def partial(path, payload, cap):
                with Path(path).open('xb') as stream: stream.write(b'{"schema":')
                Path(path).chmod(0o600)
                raise OSError('SHORT_INVENTORY_WRITE')
            finish_inventory(directory, report, {}, 'a'*64, writer=partial)
            self.assertFalse(report['inventory_finalized'])
            self.assertEqual(report['private_journal']['files']['inventory.json']['bytes'], 10)
            report['preview'] = {'synthetic': 'x'*50000}
            reduced = bounded_result(report)
            self.assertFalse(reduced['passed']); self.assertIsNone(reduced['preview'])
            self.assertEqual(reduced['failure']['code'], 'RESULT_CAP')
            self.assertIn('private_inventory_failure', reduced)
            # Rejected transport metadata can be much larger after JSON escaping.
            report['preview'] = None
            headers = {key: ['\0'*256]*8 for key in ('content-length', 'content-type', 'content-encoding', 'location')}
            report['capture']['headers'] = headers
            report['capture']['final_url'] = '\0'*2048
            report['capture']['failure']['message'] = '\0'*256
            report['capture']['failure']['message_sha256'] = hashlib.sha256(b'\0'*256).hexdigest()
            self.assertGreater(len(encoded(report)), RESULT_CAP)
            reduced = bounded_result(report)
            self.assertLessEqual(len(encoded(reduced)), RESULT_CAP)
            self.assertTrue(reduced['public_capture_headers_omitted'])
            self.assertIsNone(reduced['capture']['headers'])
            self.assertEqual(reduced['capture_headers_sha256'], contract_digest(headers))
            self.assertEqual(report['capture']['headers'], headers)


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        need(len(sys.argv) == 3, 'Use --self-test or PROTOCOL_PATH SHA256')
        run(ROOT/sys.argv[1], sys.argv[2])
