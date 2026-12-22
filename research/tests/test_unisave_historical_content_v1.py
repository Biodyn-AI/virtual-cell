"""Manufactured opaque capture/transport fixtures; no actual archived records."""
from pathlib import Path
import hashlib
import http.client
import importlib.util
import io
import json
import stat
import time
import urllib.error

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('historical_content_test_subject',
    ROOT/'scripts/acquire_unisave_historical_content_v1.py')
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def row(parent='P60484', **changes):
    value = {'accession': parent, 'database': 'Swiss-Prot',
        'entryVersion': 166 if parent == 'P60484' else 182,
        'sequenceVersion': 1 if parent == 'P60484' else 2, 'name': 'MOCK_HUMAN',
        'firstRelease': '2017_04/2017_04', 'firstReleaseDate': '12-Apr-2017',
        'lastRelease': '2017_04/2017_04', 'lastReleaseDate': '12-Apr-2017'}
    return {**value, **changes}


def synthetic_specs():
    return tuple({**item, 'metadata_record_sha256': worker.contract_digest(row(item['accession']))}
        for item in worker.REQUESTS)


def body(parent='P60484', content='MOCK opaque\nCC and SQ are uninterpreted\n', **changes):
    return json.dumps({'results': [{**row(parent, **changes), 'content': content}]}).encode()


def test_opaque_content_only_counts_and_hashes_without_token_interpretation():
    content = 'not a flat file\nFT malformed\nCC arbitrary\nΩ'
    captured = worker.parse_capture(body(content=content), synthetic_specs()[0])
    assert captured == {'schema': 'unisave_historical_opaque_content_v1',
        'accession': 'P60484', 'entryVersion': 166, 'sequenceVersion': 1,
        'metadata_record_sha256': worker.contract_digest(row()),
        'content_utf8_bytes': len(content.encode()), 'content_utf8_sha256': hashlib.sha256(content.encode()).hexdigest(),
        'content_interpreted': False}


def test_empty_content_is_explicit_zero_bytes_not_a_completeness_claim():
    captured = worker.parse_capture(body(content=''), synthetic_specs()[0])
    assert captured['content_utf8_bytes'] == 0 and captured['content_interpreted'] is False


@pytest.mark.parametrize('change', [{'name': 'CHANGED'}, {'entryVersion': 167},
    {'sequenceVersion': 2}, {'accession': 'P23443'}, {'firstRelease': 'changed'},
    {'deleted': False}, {'entryVersion': True}, {'mergedTo': None}])
def test_metadata_identity_or_strict_types_cannot_be_silently_changed(change):
    with pytest.raises(worker.AuditError): worker.parse_capture(body(**change), synthetic_specs()[0])


@pytest.mark.parametrize('raw', [b'{"results":[],"results":[]}', b'{"results":[NaN]}',
    b'{"results":[]}trailing', b'\xff', b'{"results":[]}', b'{"results":[{},{}]}'])
def test_malformed_duplicate_or_wrong_row_count_is_rejected(raw):
    with pytest.raises(worker.AuditError): worker.parse_capture(raw, synthetic_specs()[0])


@pytest.mark.parametrize('content', [None, 1, [], '\ud800'])
def test_content_must_be_a_strict_utf8_string(content):
    with pytest.raises(worker.AuditError): worker.parse_capture(body(content=content), synthetic_specs()[0])


def test_optional_metadata_is_part_of_the_exact_fingerprint():
    metadata = row(deleted=False, deletedReason='', replacingAcc=['P60484'], mergedTo=[])
    expected = {**synthetic_specs()[0], 'metadata_record_sha256': worker.contract_digest(metadata)}
    raw = json.dumps({'results': [{**metadata, 'content': 'opaque'}]}).encode()
    assert worker.parse_capture(raw, expected)['metadata_record_sha256'] == expected['metadata_record_sha256']
    with pytest.raises(worker.AuditError): worker.parse_capture(raw, synthetic_specs()[0])


def test_extra_fields_are_scope_failures():
    for payload in ({'results': [], 'warnings': []},
        {'results': [{**row(), 'content': 'opaque', 'sequence': 'FORBIDDEN'}]}):
        with pytest.raises(worker.ScopeError):
            worker.parse_capture(json.dumps(payload).encode(), synthetic_specs()[0])


class Response:
    def __init__(self, payload, url, *, fail_after=None, exception=None, status=200, headers=None):
        self.payload = io.BytesIO(payload); self.url = url; self.status = status
        self.headers = {'Content-Type': 'application/json', **(headers or {})}
        self.fail_after = fail_after; self.exception = exception; self.reads = 0; self.closed = False

    def read(self, size):
        if self.fail_after is not None and self.reads >= self.fail_after:
            raise self.exception
        self.reads += 1
        return self.payload.read(size)

    def geturl(self): return self.url
    def close(self): self.closed = True


def inspect_fake(tmp_path, opener, guard=lambda: None):
    directory = tmp_path/'new_private'
    worker.create_private(directory)
    return directory, worker.inspect_parents(directory, opener, guard, lambda: 60.0, requests=synthetic_specs())


def checkpoint_report(requests):
    return {'schema': 'unisave_historical_content_result_v1', 'passed': True,
        'failure': None, 'run_failure': None, 'protocol_sha256': '0'*64,
        'content_contract_sha256': '1'*64, 'input_sha256': {}, 'approval_sha256': {},
        'requests': requests, 'opaque_acquisition_passed': True, 'historical_content_requested': True}


def test_lazy_contract_has_only_two_fixed_metadata_urls_and_twelve_paths():
    contract = worker.contracts()
    assert len(contract['requests']) == 2 and len(worker.PHASE_FILES) == 12 and len(worker.INPUTS) == 9
    expected = '/home/ubuntu/.cache/vhcell-unisave-historical-content-v1'
    assert str(worker.PRIVATE) == worker.profile_contract()['private_journal']['path'] == expected
    for parent, request in zip(('P60484', 'P23443'), contract['requests']):
        assert request['accession'] == parent
        assert request['URL'] == 'https://rest.uniprot.org/unisave/'+parent+'?format=json&includeContent=true&versions='+str(request['entryVersion'])+'&download=false&uniqueSequences=false'
    assert worker.NoRedirect().redirect_request(None, None, 302, 'redirect', {}, 'https://example.org/') is None


def test_both_independent_parents_are_attempted_after_transport_failure(tmp_path):
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1: raise TimeoutError('mock only')
        return Response(body('P23443'), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 2 and report['failure'] is None
    assert report['requests'][0]['opaque_capture_passed'] is False
    assert report['requests'][1]['opaque_capture_passed'] is True
    assert (directory/'P60484_v166.json').read_bytes() == b''
    assert (directory/'P23443_v182.json').read_bytes() == body('P23443')


def test_late_response_close_failure_cannot_promote_a_successful_body(tmp_path):
    class BadClose(Response):
        def close(self): raise OSError('manufactured close failure')
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        parent = 'P60484' if len(calls) == 1 else 'P23443'
        response_type = BadClose if len(calls) == 1 else Response
        return response_type(body(parent), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    failed = report['requests'][0]
    assert len(calls) == 2 and failed['failure']['code'] == 'TRANSPORT_ERROR'
    assert failed['opaque_capture_passed'] is False and failed['opaque_capture'] is None
    assert not all(item['opaque_capture_passed'] for item in report['requests'])
    assert (directory/'P60484_v166.json').read_bytes() == body()


def test_scope_violation_stops_second_parent_but_keeps_received_body(tmp_path):
    calls = []
    raw = b'{"results":[],"content":"FORBIDDEN MOCK"}'
    def opener(request, timeout):
        calls.append(request.full_url); return Response(raw, request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 1 and report['failure']['code'] == 'UNEXPECTED_FIELDS'
    assert report['requests'][1]['attempted'] is False
    assert (directory/'P60484_v166.json').read_bytes() == raw
    assert (directory/'P23443_v182.json').read_bytes() == b''


def test_close_failure_does_not_mask_a_primary_scope_stop(tmp_path):
    class BadClose(Response):
        def close(self): raise OSError('manufactured close failure')
    calls = []
    raw = b'{"results":[],"extra":"scope violation"}'
    def opener(request, timeout):
        calls.append(request.full_url); return BadClose(raw, request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 1 and report['failure']['code'] == 'UNEXPECTED_FIELDS'
    assert (directory/'P60484_v166.json').read_bytes() == raw
    assert (directory/'P23443_v182.json').read_bytes() == b''


def test_retains_oversize_sentinel_and_still_tries_other_parent(tmp_path):
    calls = []
    raw = b' '*131073
    def opener(request, timeout):
        calls.append(request.full_url)
        return Response(raw if len(calls) == 1 else body('P23443'), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 2
    assert report['requests'][0]['failure']['code'] == 'BODY_TOO_LARGE'
    assert report['requests'][0]['received_bytes'] == 131073
    assert (directory/'P60484_v166.json').read_bytes() == raw
    assert report['requests'][1]['opaque_capture_passed'] is True


def test_incomplete_read_partial_bytes_are_saved_before_failure(tmp_path):
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            return Response(b'prefix', request.full_url, fail_after=1,
                exception=http.client.IncompleteRead(b' tail', 12))
        return Response(body('P23443'), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert (directory/'P60484_v166.json').read_bytes() == b'prefix tail'
    assert report['requests'][0]['received_bytes'] == len(b'prefix tail')
    assert report['requests'][0]['failure']['code'] == 'INCOMPLETE_READ'
    assert report['requests'][1]['opaque_capture_passed'] is True


def test_global_guard_stops_remaining_requests_without_losing_prefix(tmp_path):
    calls = []; guards = []
    def opener(request, timeout):
        calls.append(request.full_url); return Response(body(), request.full_url)
    def guard():
        guards.append(True)
        if len(guards) == 3: raise worker.ResourceError('MOCK_GLOBAL_FLOOR')
    directory, report = inspect_fake(tmp_path, opener, guard)
    assert len(calls) == 1 and report['failure']['code'] == 'MOCK_GLOBAL_FLOOR'
    assert report['requests'][1]['attempted'] is False
    assert (directory/'P60484_v166.json').read_bytes() == body()


@pytest.mark.parametrize('status,headers,code', [
    (503, {}, 'HTTP_STATUS'), (200, {'Content-Encoding': 'gzip'}, 'HTTP_ENCODING'),
    (200, {'Content-Type': 'text/plain'}, 'HTTP_CONTENT_TYPE'),
    (200, {'Content-Length': '999999'}, 'HTTP_LENGTH')])
def test_wrong_response_envelopes_are_not_interpreted_as_metadata(tmp_path, status, headers, code):
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        return Response(body('P60484') if len(calls)==1 else body('P23443'), request.full_url,
            status=status if len(calls)==1 else 200, headers=headers if len(calls)==1 else None)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 2 and report['requests'][0]['failure']['code'] == code
    assert (directory/'P60484_v166.json').read_bytes() == b''
    assert report['requests'][1]['opaque_capture_passed'] is True


def test_final_URL_is_recorded_and_mismatch_rejected_before_body(tmp_path):
    responses = []
    def opener(request, timeout):
        response = Response(body('P60484') if not responses else body('P23443'),
            'https://example.org/changed' if not responses else request.full_url)
        responses.append(response); return response
    directory, report = inspect_fake(tmp_path, opener)
    first = report['requests'][0]
    assert first['final_URL_matches'] is False
    assert first['final_URL_sha256'] == hashlib.sha256(b'https://example.org/changed').hexdigest()
    assert first['failure']['code'] == 'HTTP_FINAL_URL'
    assert responses[0].payload.tell() == 0 and (directory/'P60484_v166.json').read_bytes() == b''


def test_invalid_IncompleteRead_chunk_is_rejected_before_write(tmp_path):
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            return Response(b'', request.full_url, fail_after=0,
                exception=http.client.IncompleteRead(b'X'*65537, 1))
        return Response(body('P23443'), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert report['requests'][0]['failure']['code'] == 'HTTP_READ_BOUND'
    assert (directory/'P60484_v166.json').read_bytes() == b''
    assert report['requests'][1]['opaque_capture_passed'] is True


def test_escaped_headers_stay_full_privately_and_public_hashes_fit(tmp_path):
    def opener(request, timeout):
        parent = 'P60484' if 'P60484' in request.full_url else 'P23443'
        return Response(body(parent), request.full_url,
            headers={key: '\0'*256 for key in ('ETag', 'Date', 'Last-Modified')})
    directory, outcome = inspect_fake(tmp_path, opener)
    report = checkpoint_report(outcome['requests'])
    worker.finish_private(directory, report)
    path = tmp_path/'public.json'; worker.write_public(path, report, lambda pending: None)
    saved = json.loads(path.read_bytes()); inventory = json.loads((directory/'inventory.json').read_bytes())
    assert len(path.read_bytes()) <= 8192 and saved['passed'] is True
    assert inventory['requests'] == outcome['requests']
    for public, full in zip(saved['requests'], inventory['requests']):
        assert 'response_headers' not in public
        assert public['response_headers_sha256'] == hashlib.sha256(worker.encoded(full['response_headers'])).hexdigest()


def test_inventory_failure_still_permits_bounded_public_failure(tmp_path, monkeypatch):
    directory = tmp_path/'new_private'; worker.create_private(directory)
    def bad_snapshot(path): raise worker.AuditError('MOCK_INVENTORY_AUTH')
    monkeypatch.setattr(worker, 'private_snapshot', bad_snapshot)
    report = {'passed': True, 'failure': None, 'run_failure': None}
    worker.finish_private(directory, report)
    assert report['passed'] is False and report['failure']['code'] == 'MOCK_INVENTORY_AUTH'
    path = tmp_path/'public.json'
    worker.write_public(path, report, lambda pending: pytest.fail('must not repeat a failed guard'))
    assert json.loads(path.read_bytes())['passed'] is False


def test_partial_inventory_failure_refreshes_the_actual_three_file_snapshot(tmp_path, monkeypatch):
    directory = tmp_path/'new_private'; worker.create_private(directory)
    def partial_write(path, payload):
        path.write_bytes(payload[:17]); path.chmod(0o600)
        raise OSError('manufactured partial write')
    monkeypatch.setattr(worker, 'exclusive_write', partial_write)
    report = checkpoint_report([]); worker.finish_private(directory, report)
    assert report['passed'] is False and report['inventory_finalized'] is False
    files = report['private_journal']['files']
    assert set(files) == set(worker.PRIVATE_FILES) and files['inventory.json']['bytes'] == 17


def test_final_failed_floor_still_writes_bounded_failure_receipt(tmp_path):
    calls = []
    def guard(pending):
        calls.append(pending); raise worker.ResourceError('MOCK_FINAL_FLOOR')
    path = tmp_path/'public.json'
    worker.write_public(path, {'passed': True, 'failure': None}, guard)
    saved = json.loads(path.read_bytes())
    assert len(calls) == 1 and saved['passed'] is False
    assert saved['failure']['code'] == 'MOCK_FINAL_FLOOR'
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError): worker.write_public(path, saved, guard)


def test_oversized_public_candidate_has_a_false_receipt_not_a_silent_abort(tmp_path):
    path = tmp_path/'public.json'
    report = {'schema': 'synthetic', 'passed': True, 'failure': None, 'future_field': 'X'*9000,
        'inventory_finalized': False, 'private_snapshot_failure': {'code': 'MOCK_SNAPSHOT'}}
    worker.write_public(path, report, lambda pending: None)
    saved = json.loads(path.read_bytes())
    assert saved['passed'] is False and saved['failure']['code'] == 'RESULT_CAP'
    assert saved['inventory_finalized'] is False and saved['private_snapshot_failure'] == {'code': 'MOCK_SNAPSHOT'}
    assert saved['full_public_candidate_bytes'] > 8192 and len(path.read_bytes()) <= 8192


def test_request_alarm_bounds_the_whole_synthetic_operation():
    with pytest.raises(TimeoutError):
        with worker.request_alarm(.03): time.sleep(.10)
