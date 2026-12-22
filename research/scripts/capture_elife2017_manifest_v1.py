"""Capture one official metadata object; never request its linked objects."""
import ast
from contextlib import contextmanager
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/capture_elife2017_manifest_v1.py'
PLAN_NOTE = 'docs/ELIFE2017_MANIFEST_CAPTURE_V1_PLAN.md'
PHASE = 'elife2017_manifest_capture_v1'
POLICY = 'results/resource_budget_phase_v105.json'
RAW = 'artifacts/elife2017_manifest_capture_v1/manifest.raw.json'
RESULT = 'results/elife2017_manifest_capture_v1.json'
ROOT_PRODUCER = 'code_history/review_elife2017_manifest_capture_root_v1.py'
SAVED_PRODUCER = 'code_history/review_elife2017_manifest_saved_v1.py'
APPROVALS = ('results/elife2017_manifest_capture_root_review_v1.json',
             'results/elife2017_manifest_capture_prelaunch_review_v1.json')
DRAFT = 'models/elife2017_manifest_capture_draft_v1.json'
FINAL = 'models/elife2017_manifest_capture_v1.json'
AUTHOR_FILES = (SELF, PLAN_NOTE)
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/elife2017_manifest_saved_review_v1.json', DRAFT, FINAL,
    *APPROVALS, RAW, RESULT, 'results/elife2017_manifest_capture_preservation_v1.json')
FIXED_PINS = {POLICY: 'c9efdfcd7451e0edc7f27850cc593fd9012113f89d523e0ab5b1e35a78a5c379'}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
URL = 'https://pmc-oa-opendata.s3.amazonaws.com/metadata/PMC5730373.1.json'
MEDIA = 's3://pmc-oa-opendata/PMC5730373.1/elife-27293-code1.zip?md5=96778b769d2c54ed129d285cc8ff3719'
TITLE = 'Akt regulation of glycolysis mediates bioenergetic stability in epithelial cells'
BODY_CAP = 16384
LIMITS = {'CPU_seconds': 15, 'whole_wall_seconds': 30, 'request_seconds': 15,
    'RSS_bytes': 268435456, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}


def require(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def parse_json(payload):
    def unique(pairs):
        output = {}
        for key, value in pairs:
            require(key not in output, 'DUPLICATE_JSON_KEY'); output[key] = value
        return output
    return json.loads(payload.decode('utf-8'), object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def read(path):
    return parse_json(Path(path).read_bytes())


def audit_manifest(payload):
    require(type(payload) is bytes and 0 < len(payload) <= BODY_CAP, 'MANIFEST_BYTES')
    obj = parse_json(payload)
    expected = {'pmcid': 'PMC5730373', 'version': 1, 'pmid': 29239720,
        'doi': '10.7554/eLife.27293', 'title': TITLE, 'license_code': 'CC BY',
        'is_pmc_openaccess': True, 'is_manuscript': False, 'is_historical_ocr': False,
        'is_retracted': False, 'mid': None}
    require(type(obj) is dict and all(key in obj and type(obj.get(key)) is type(value) and obj.get(key) == value
        for key, value in expected.items()), 'MANIFEST_IDENTITY')
    media = obj.get('media_urls')
    require(type(media) is list and all(type(item) is str for item in media)
        and media.count(MEDIA) == 1, 'UNIQUE_ARCHIVE_URI')
    base = MEDIA.split('?', 1)[0]
    require([item for item in media if item.split('?', 1)[0].split('#', 1)[0] == base] == [MEDIA],
        'CONFLICTING_ARCHIVE_URI')
    require(all(type(obj.get(key)) is str for key in ('xml_url', 'text_url', 'pdf_url')), 'METADATA_LINK_TYPES')
    return {**expected, 'archive_media_uri': MEDIA, 'archive_manifest_md5': '96778b769d2c54ed129d285cc8ff3719',
        'media_urls_count': len(media), 'reacquired_raw_identity_to_discovery_claimed': False,
        'code_license_inferred_from_article': False, 'relation_to_2026_pipeline_established': False}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, url):
        return None


@contextmanager
def request_deadline(started):
    """Bound open/read/response-close while preserving the outer due time."""
    previous_handler = signal.getsignal(signal.SIGALRM)
    anchor = time.monotonic()
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    outer_due = anchor + previous_timer[0] if previous_timer[0] > 0 else None
    due = started + LIMITS['request_seconds']
    whole_first = outer_due is not None and outer_due <= due
    if whole_first: due = outer_due
    def restore():
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        remaining = max(1e-6, outer_due - time.monotonic()) if outer_due is not None else 0
        signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])
    def expired(*args):
        # Reactivate the outer deadline before exception cleanup/close work.
        restore()
        raise TimeoutError('WHOLE_WALL' if whole_first else 'REQUEST_WALL')
    try:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, due - time.monotonic()))
        yield
    finally:
        restore()


def capture_manifest(path, opener=None):
    """One request, no redirects/retries; every written prefix remains exact."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    record = {'URL': URL, 'attempted': False, 'http_status': None, 'response_headers': None,
        'final_URL_sha256': None, 'final_URL_matches': False, 'received_bytes': 0,
        'raw_sha256': hashlib.sha256(b'').hexdigest(), 'eof': False, 'failure': None,
        'request_elapsed_seconds': None}
    response = None
    with os.fdopen(descriptor, 'wb') as stream:
        request_started = time.monotonic()
        with request_deadline(request_started):
            try:
                if opener is None: opener = urllib.request.build_opener(NoRedirect())
                request = urllib.request.Request(URL, headers={'Accept': 'application/json', 'Accept-Encoding': 'identity'})
                record['attempted'] = True
                response = opener.open(request, timeout=LIMITS['request_seconds'])
                record['http_status'] = response.status
                final_url = response.geturl()
                record['final_URL_sha256'] = hashlib.sha256(final_url.encode('utf-8')).hexdigest()
                record['final_URL_matches'] = final_url == URL
                headers = {key: response.headers.get(key) for key in ('Content-Type', 'Content-Encoding', 'Content-Length')}
                if not all(value is None or (type(value) is str and len(value.encode('utf-8')) <= cap)
                        for value, cap in zip(headers.values(), (128, 32, 24))):
                    record['rejected_headers_sha256'] = contract_digest(headers)
                    raise ValueError('HEADER_CAP')
                record['response_headers'] = headers
                require(type(response.status) is int and response.status == 200 and record['final_URL_matches'], 'HTTP_ENVELOPE')
                require((headers['Content-Type'] or '').split(';', 1)[0].strip().lower()
                    in ('application/json', 'application/octet-stream', 'binary/octet-stream'), 'CONTENT_TYPE')
                require((headers['Content-Encoding'] or '').lower() in ('', 'identity'), 'CONTENT_ENCODING')
                length = headers['Content-Length']
                require(length is None or (length.isascii() and length.isdecimal() and int(length) <= BODY_CAP), 'CONTENT_LENGTH')
                while True:
                    amount = min(4096, BODY_CAP + 1 - record['received_bytes'])
                    require(amount > 0, 'BODY_CAP')
                    partial_error = None
                    try: block = response.read(amount)
                    except http.client.IncompleteRead as error:
                        block, partial_error = error.partial, error
                    # Check even error.partial BEFORE writing: invalid transport
                    # return values must not escape the registered prefix cap.
                    require(type(block) is bytes and len(block) <= amount, 'READ_BOUND')
                    if block:
                        require(stream.write(block) == len(block), 'SHORT_WRITE')
                        stream.flush(); os.fsync(stream.fileno())
                        record['received_bytes'] += len(block)
                    if partial_error is not None: raise partial_error
                    if not block: record['eof'] = True; break
                    require(record['received_bytes'] <= BODY_CAP, 'BODY_CAP')
                require(length is None or int(length) == record['received_bytes'], 'LENGTH_MISMATCH')
            except Exception as error:
                if record['http_status'] is None and type(getattr(error, 'code', None)) is int:
                    record['http_status'] = error.code
                    if hasattr(error, 'close'): response = error
                record['failure'] = {'code': type(error).__name__, 'detail': str(error)[:80]}
            finally:
                if response is not None:
                    try: response.close()
                    except Exception as error:
                        if record['failure'] is None: record['failure'] = {'code': type(error).__name__, 'detail': 'RESPONSE_CLOSE'}
        record['request_elapsed_seconds'] = time.monotonic() - request_started
    # Hash the actual file prefix, including any partial OS write on failure.
    actual = Path(path).read_bytes()
    record.update(received_bytes=len(actual), raw_sha256=hashlib.sha256(actual).hexdigest())
    require(len(actual) <= BODY_CAP + 1, 'RAW_CAP')
    if record['failure'] is None and not 0 <= record['request_elapsed_seconds'] <= LIMITS['request_seconds']:
        record['failure'] = {'code': 'TimeoutError', 'detail': 'REQUEST_WALL'}
    return record


def contracts():
    return {'schema': 'elife2017_manifest_capture_contract_v1', 'URL': URL, 'archive_media_uri': MEDIA,
        'semantic_identity': {'pmcid': 'PMC5730373', 'version': 1, 'pmid': 29239720,
            'doi': '10.7554/eLife.27293', 'title': TITLE, 'license_code': 'CC BY'},
        'maximum_GET_calls': 1, 'redirects_retries_fallbacks': 0, 'accepted_body_bytes': BODY_CAP,
        'request_deadline': 'absolute_open_read_close_preserving_whole_deadline',
        'retained_prefix_bytes': BODY_CAP + 1, 'linked_object_GET_calls': 0,
        'code_execution_or_dataset_interpretation': False, 'discovery_raw_identity_claimed': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 98304, 'maximum_result_bytes': 4096,
        'independent_saved_review_maximum_bytes': 24576, 'result_path': RESULT,
        'raw_path': RAW, 'maximum_raw_bytes': BODY_CAP + 1, 'new_private_bytes': 0, 'limits': LIMITS}


def require_plan(plan, frozen=True):
    require(all(plan.get(key) == value for key, value in profile_contract().items())
        and set(plan.get('input_sha256', {})) == set(INPUTS)
        and plan.get('phase_files') == list(PHASE_FILES) and plan.get('status') in ('DRAFT', 'FROZEN'), 'PLAN')
    if frozen: require(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVALS')


def verify_map(mapping):
    for name, checksum in mapping.items():
        path = ROOT / name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and not path.is_symlink()
            and path.resolve().is_relative_to(ROOT) and path.is_file() and digest(path) == checksum, 'PUBLIC_PIN')


def authenticate(plan):
    require(all(plan['input_sha256'].get(name) == checksum for name, checksum in FIXED_PINS.items()), 'FIXED_PIN')
    verify_map(plan['input_sha256'])


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    require(all(read(ROOT / name)['passed'] is True for name in APPROVALS), 'APPROVAL_FAILED')


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT / POLICY)
    phase_bytes = sum((ROOT / name).stat().st_size for name in PHASE_FILES if (ROOT / name).is_file())
    remaining = (sum(row['remaining_bytes'] for row in policy['open_phases'].values())
        + policy['reserved_future_output_bytes'] + sum(policy['new_private_caches'].values()))
    # Full sealed future allowances include the separate archive phase. No
    # parent artifact tree, private cache or linked object is traversed.
    memory = next(int(row.split()[1]) * 1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    require(phase_bytes + extra <= 98304 and PHASE in policy['open_phases']
        and policy['project_upper_bound_after_remaining'] < policy['maximum_project_path_visible_bytes']
        and policy['filesystem_free_lower_bound_after_all_reserves'] >= policy['minimum_filesystem_free_bytes']
        and shutil.disk_usage(ROOT).free - remaining - extra >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss * 1024 <= LIMITS['RSS_bytes'] and usage.ru_utime + usage.ru_stime < 15, 'RESOURCES')


def write_result(path, report):
    payload = encoded(report)
    if len(payload) > 4096:
        report = {key: report[key] for key in ('schema', 'protocol_sha256', 'metadata_contract_sha256',
            'input_sha256', 'approval_sha256', 'raw_file', 'all_public_pins_unchanged_after',
            'raw_unchanged_after_capture', 'HTTP_calls', 'archive_HTTP_calls', 'source_execution_calls', 'new_private_bytes')}
        report.update(passed=False, failure={'code': 'RESULT_CAP'}, candidate_bytes=len(payload),
            candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(report)
    require(len(payload) <= 4096, 'RESULT_CAP')
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        require(stream.write(payload) == len(payload), 'SHORT_RESULT_WRITE'); stream.flush(); os.fsync(stream.fileno())
    return report


def run(protocol_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    def expired(*args): raise TimeoutError('WHOLE_WALL')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(1e-6, 30 - (time.monotonic() - started)))
    require(digest(ROOT / FINAL) == protocol_sha, 'PROTOCOL_SHA')
    plan = read(ROOT / FINAL); require_plan(plan); authenticate(plan); verify_approvals(plan)
    require(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'CONTRACT_SHA')
    require(not any(path.exists() or path.is_symlink() for path in (ROOT / RESULT, ROOT / RAW)), 'FRESH_OUTPUTS')
    resources(plan, prelaunch=True)
    report = {'schema': 'elife2017_manifest_capture_result_v1', 'passed': False, 'failure': None,
        'protocol_sha256': protocol_sha, 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan['approval_sha256'],
        'capture': None, 'manifest_audit': None, 'raw_file': None,
        'all_public_pins_unchanged_after': False, 'raw_unchanged_after_capture': False,
        'HTTP_calls': None, 'archive_HTTP_calls': 0, 'source_execution_calls': 0, 'new_private_bytes': 0}
    try:
        (ROOT / RAW).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        capture = capture_manifest(ROOT / RAW); report['capture'] = capture
        report['HTTP_calls'] = int(capture['attempted'])
        require(capture['failure'] is None and capture['eof'], 'CAPTURE_FAILED')
        report['manifest_audit'] = audit_manifest((ROOT / RAW).read_bytes())
        report['passed'] = True
    except Exception as error:
        report['failure'] = {'code': type(error).__name__, 'detail': str(error)[:80]}
    try:
        # Bind even a partial file if capture raised during a write/close.
        require((ROOT / RAW).is_file() and not (ROOT / RAW).is_symlink(), 'RAW_FILE')
        (ROOT / RAW).chmod(0o400)
        report['raw_file'] = {'path': RAW, 'bytes': (ROOT / RAW).stat().st_size,
            'sha256': digest(ROOT / RAW), 'mode': 0o400}
        require(report['raw_file']['bytes'] <= BODY_CAP + 1, 'RAW_CAP')
        if report['capture'] is not None:
            require(report['raw_file']['bytes'] == report['capture']['received_bytes']
                and report['raw_file']['sha256'] == report['capture']['raw_sha256'], 'CAPTURE_PREFIX_CHANGED')
        authenticate(plan); verify_approvals(plan)
        report['all_public_pins_unchanged_after'] = True
        require(report['raw_file'] is not None and digest(ROOT / RAW) == report['raw_file']['sha256']
            and (ROOT / RAW).stat().st_size == report['raw_file']['bytes']
            and (ROOT / RAW).stat().st_mode & 0o777 == 0o400, 'RAW_PRESERVATION')
        report['raw_unchanged_after_capture'] = report['capture'] is not None
        resources(plan, extra=len(encoded(report)))
        require(time.monotonic() - started < 30, 'WHOLE_WALL')
    except Exception as error:
        report['passed'] = False
        report['final_check_failure'] = {'code': type(error).__name__, 'detail': str(error)[:80]}
        if report['failure'] is None: report['failure'] = report['final_check_failure']
    report['elapsed_seconds'] = time.monotonic() - started
    saved = write_result(ROOT / RESULT, report)
    print(json.dumps({'passed': saved['passed'], 'result_sha256': digest(ROOT / RESULT)}))
    return saved['passed']


class Manufactured(unittest.TestCase):
    @staticmethod
    def manifest():
        return {'pmcid': 'PMC5730373', 'version': 1, 'pmid': 29239720,
            'doi': '10.7554/eLife.27293', 'title': TITLE, 'license_code': 'CC BY',
            'is_pmc_openaccess': True, 'is_manuscript': False, 'is_historical_ocr': False,
            'is_retracted': False, 'mid': None, 'media_urls': [MEDIA],
            'xml_url': 'unrequested', 'text_url': 'unrequested', 'pdf_url': 'unrequested'}

    def test_semantic_identity_and_duplicates(self):
        manifest = self.manifest()
        self.assertEqual(audit_manifest(encoded(manifest))['archive_media_uri'], MEDIA)
        absent = dict(manifest); del absent['mid']
        with self.assertRaises(ValueError): audit_manifest(encoded(absent))
        for key, value in [('version', True), ('doi', 'wrong'), ('is_pmc_openaccess', 1),
                           ('license_code', 'CC BY-NC'), ('media_urls', [MEDIA, MEDIA]),
                           ('media_urls', [MEDIA, MEDIA.split('?')[0] + '?md5=wrong'])]:
            changed = {**manifest, key: value}
            with self.assertRaises(ValueError): audit_manifest(encoded(changed))
        audit_manifest(encoded({**manifest, 'media_urls': [MEDIA, 'unrelated', 'unrelated']}))
        with self.assertRaises(ValueError): audit_manifest(b'{"pmcid":1,"pmcid":2}')
        with self.assertRaises(ValueError): audit_manifest(b'{"x":NaN}')

    @staticmethod
    def response(payload, final_url=URL, close_error=False):
        class Response(io.BytesIO):
            status = 200
            headers = {'Content-Type': 'application/json', 'Content-Encoding': 'identity'}
            def geturl(self): return final_url
            def close(self):
                super().close()
                if close_error: raise OSError('synthetic close')
        return Response(payload)

    def test_capture_cap_envelope_close_and_exclusive_prefix(self):
        class Opener:
            def __init__(self, response): self.response = response; self.calls = 0
            def open(self, request, timeout): self.calls += 1; return self.response
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'raw'
            opener = Opener(self.response(b'x' * (BODY_CAP + 2)))
            capture = capture_manifest(path, opener)
            self.assertEqual((len(path.read_bytes()), opener.calls), (BODY_CAP + 1, 1))
            self.assertIsNotNone(capture['failure']); self.assertFalse(capture['eof'])
            self.assertEqual(capture['raw_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError): capture_manifest(path, opener)
            wrong = Path(folder) / 'wrong'
            record = capture_manifest(wrong, Opener(self.response(b'closed', 'https://example.invalid/')))
            self.assertEqual(wrong.read_bytes(), b''); self.assertFalse(record['final_URL_matches'])
            closed = capture_manifest(Path(folder) / 'closed', Opener(self.response(b'{}', close_error=True)))
            self.assertTrue(closed['eof']); self.assertIsNotNone(closed['failure'])
            report = {'schema': 'fixture', 'protocol_sha256': '1' * 64,
                'metadata_contract_sha256': '2' * 64, 'input_sha256': {}, 'approval_sha256': {},
                'raw_file': None, 'all_public_pins_unchanged_after': True, 'raw_unchanged_after_capture': False,
                'HTTP_calls': 1, 'archive_HTTP_calls': 0, 'source_execution_calls': 0, 'new_private_bytes': 0,
                'large': '\x00' * 1000}
            self.assertFalse(write_result(Path(folder) / 'result', report)['passed'])

    def test_incomplete_read_retains_only_bounded_returned_prefix(self):
        class Response:
            status = 200; headers = {'Content-Type': 'application/json'}
            def geturl(self): return URL
            def read(self, amount): raise http.client.IncompleteRead(b'partial', 20)
            def close(self): pass
        class Opener:
            def open(self, request, timeout): return Response()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'partial'
            record = capture_manifest(path, Opener())
            self.assertEqual(path.read_bytes(), b'partial')
            self.assertEqual(record['failure']['code'], 'IncompleteRead')
            self.assertFalse(record['eof'])

    def test_absolute_request_alarm_preserves_outer_deadline(self):
        state = {'now': 0.0, 'deadline': 30.0}
        def outer(*args): raise AssertionError('unexpected whole deadline')
        state['handler'] = outer
        def gettimer(which):
            return (max(0.0, state['deadline'] - state['now']) if state['deadline'] else 0.0, 0.0)
        def settimer(which, seconds, interval=0.0):
            old = gettimer(which); state['deadline'] = state['now'] + seconds if seconds else None
            return old
        def handler(which, value):
            old = state['handler']; state['handler'] = value; return old
        response = self.response(b'{}'); original_read = response.read
        original_close = response.close
        def cleanup():
            state['restored_before_close'] = state['handler'] is outer and state['deadline'] == 30.0
            original_close()
        response.close = cleanup
        def dribble(amount):
            state['now'] = 16.0
            if state['deadline'] and state['now'] >= state['deadline']:
                state['handler'](signal.SIGALRM, None)
            return original_read(amount)
        response.read = dribble
        class Opener:
            def open(self, request, timeout): return response
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(time, 'monotonic', side_effect=lambda: state['now']), \
                mock.patch.object(signal, 'getsignal', side_effect=lambda which: state['handler']), \
                mock.patch.object(signal, 'signal', side_effect=handler), \
                mock.patch.object(signal, 'getitimer', side_effect=gettimer), \
                mock.patch.object(signal, 'setitimer', side_effect=settimer):
            capture = capture_manifest(Path(folder) / 'dribble', Opener())
            self.assertIsNotNone(capture['failure'])
            self.assertEqual(capture['request_elapsed_seconds'], 16.0)
            self.assertIs(state['handler'], outer)
            self.assertEqual(state['deadline'], 30.0)
            self.assertTrue(state['restored_before_close'])


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        unittest.main(argv=[sys.argv[0]])
    else:
        raise SystemExit(0 if run(*sys.argv[1:]) else 1)
