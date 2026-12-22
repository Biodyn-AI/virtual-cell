"""Manufactured metadata and transport tests; no live UniSave requests."""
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
SPEC = importlib.util.spec_from_file_location(
    'unisave_metadata_test_subject', ROOT/'scripts/inspect_unisave_reference_metadata_v1.py')
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def row(parent='P60484', version=2, first='15-Feb-2017', last='10-May-2017', **changes):
    value = {'accession': parent, 'database': 'Swiss-Prot', 'entryVersion': version,
        'sequenceVersion': 1, 'name': 'MOCK_HUMAN',
        'firstRelease': 'UniProt 2017_02/2017_02', 'firstReleaseDate': first,
        'lastRelease': '2017_05/2017_05', 'lastReleaseDate': last}
    value.update(changes)
    return value


def body(parent='P60484', middle=None):
    records = [row(parent, 3, '04-Nov-2026', '04-Nov-2026'),
        middle if middle is not None else row(parent),
        row(parent, 1, '01-Jan-2000', '01-Jan-2010')]
    return json.dumps({'results': records}).encode()


def test_official_fixture_shape_compound_labels_and_date_format():
    fixture = {'results': [{'accession': 'P23443', 'database': 'TrEMBL',
        'entryVersion': 9, 'firstRelease': '2021_02/2021_02',
        'firstReleaseDate': '07-Apr-2021', 'lastRelease': '2022_01/2022_01',
        'lastReleaseDate': '23-Feb-2022', 'name': 'MOCK_HUMAN', 'sequenceVersion': 1}]}
    report = worker.parse_history(json.dumps(fixture).encode(), 'P23443')
    assert report['metadata_records'] == 1
    assert report['candidate_status'] == 'missing'
    assert report['metadata_record_array_sha256'] == hashlib.sha256(worker.encoded(fixture['results'])).hexdigest()
    assert fixture['results'][0]['firstRelease'] == '2021_02/2021_02'


def test_unique_historical_entry_and_repeated_canonical_sequence_versions():
    raw = body()
    report = worker.parse_history(raw, 'P60484')
    assert report['metadata_records'] == 3
    assert report['entry_version_min'] == 1 and report['entry_version_max'] == 3
    assert report['candidate_status'] == 'unique_explicit_interval'
    assert report['explicit_interval_candidate_count'] == 1
    assert report['current_interval_uncertainty'] is False
    assert report['candidate'] == {'row_index': 1, 'entryVersion': 2, 'sequenceVersion': 1,
        'database': 'Swiss-Prot', 'firstReleaseDate': '15-Feb-2017',
        'lastReleaseDate': '10-May-2017', 'record_sha256': hashlib.sha256(worker.encoded(row())).hexdigest()}
    assert raw == body()


@pytest.mark.parametrize('date_text', ['12-Apr-2017', '12-APR-2017', '12-apr-2017'])
def test_explicit_english_months_and_inclusive_target_day(date_text):
    report = worker.parse_history(body(middle=row(first=date_text, last=date_text)), 'P60484')
    assert report['candidate_status'] == 'unique_explicit_interval'
    assert report['candidate']['firstReleaseDate'] == date_text


def test_missing_ambiguous_and_current_sentinel_cases_do_not_guess():
    cases = [([], 'missing'),
        ([row(version=3, first='01-Jan-2026', last='01-Jan-2026'),
          row(version=2), row(version=1)], 'ambiguous'),
        ([row(version=1, first='01-Jan-2010', last='01-Jan-2010')], 'unresolved_current_interval')]
    for records, status in cases:
        report = worker.parse_history(json.dumps({'results': records}).encode(), 'P60484')
        assert report['candidate_status'] == status and report['candidate'] is None


@pytest.mark.parametrize('changes', [{'deleted': True}, {'mergedTo': ['Q00001']}])
def test_positive_status_marker_is_not_promoted_to_candidate(changes):
    report = worker.parse_history(body(middle=row(**changes)), 'P60484')
    assert report['candidate_status'] == 'unresolved_status_marker'
    assert report['candidate'] is None


def test_typed_optional_metadata_is_preserved_in_full_record_digest():
    middle = row(deleted=False, deletedReason='historical note', replacingAcc=['Q00001'], mergedTo=[])
    report = worker.parse_history(body(middle=middle), 'P60484')
    assert report['candidate']['record_sha256'] == hashlib.sha256(worker.encoded(middle)).hexdigest()


@pytest.mark.parametrize('changes', [
    {'entryVersion': True}, {'sequenceVersion': 1.0}, {'sequenceVersion': 2147483648}, {'entryVersion': 0},
    {'accession': 'P23443'}, {'firstReleaseDate': '2017-04-12'},
    {'firstReleaseDate': '29-Feb-2017'}, {'firstReleaseDate': '12-XYZ-2017'},
    {'lastReleaseDate': '01-Jan-2010'}, {'deleted': 'false'},
    {'replacingAcc': [2]}, {'deletedReason': None}, {'mergedTo': None}])
def test_wrong_types_dates_parent_or_null_optional_metadata_fail(changes):
    with pytest.raises(worker.AuditError):
        worker.parse_history(body(middle=row(**changes)), 'P60484')


def test_duplicate_versions_and_wrong_order_are_not_silently_repaired():
    for records in ([row(version=2), row(version=2)], [row(version=1), row(version=2)]):
        with pytest.raises(worker.AuditError):
            worker.parse_history(json.dumps({'results': records}).encode(), 'P60484')


@pytest.mark.parametrize('raw', [b'{"results":[],"results":[]}',
    b'{"results":[{"entryVersion":NaN}]}', b'{"results":[]}garbage', b'\xff'])
def test_duplicate_keys_nonfinite_or_trailing_json_are_rejected(raw):
    with pytest.raises(worker.AuditError): worker.parse_history(raw, 'P60484')


@pytest.mark.parametrize('raw', [b'{"results":[],"content":null}',
    b'{"results":[],"warnings":[]}', b'{"results":[{"content":"MOCK FORBIDDEN"}]}',
    json.dumps({'results': [row(extra='unregistered')]}).encode()])
def test_content_or_unregistered_fields_are_scope_failures(raw):
    with pytest.raises(worker.ScopeError): worker.parse_history(raw, 'P60484')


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
    return directory, worker.inspect_parents(directory, opener, guard, lambda: 60.0)


def checkpoint_report(requests):
    return {'schema': 'unisave_reference_metadata_result_v1', 'passed': True,
        'failure': None, 'run_failure': None, 'protocol_sha256': '0'*64,
        'metadata_contract_sha256': '1'*64, 'input_sha256': {}, 'approval_sha256': {},
        'requests': requests, 'metadata_audit_passed': True, 'candidate_coverage': {}}


def test_lazy_contract_has_only_two_fixed_metadata_urls_and_twelve_paths():
    contract = worker.contracts()
    assert len(contract['requests']) == 2 and len(worker.PHASE_FILES) == 12 and len(worker.INPUTS) == 6
    for parent, request in zip(('P60484', 'P23443'), contract['requests']):
        assert request['accession'] == parent
        assert request['URL'] == 'https://rest.uniprot.org/unisave/'+parent+'?format=json&includeContent=false&download=false&uniqueSequences=false'
    assert worker.NoRedirect().redirect_request(None, None, 302, 'redirect', {}, 'https://example.org/') is None


def test_both_independent_parents_are_attempted_after_transport_failure(tmp_path):
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1: raise TimeoutError('mock only')
        return Response(body('P23443'), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 2 and report['failure'] is None
    assert report['requests'][0]['metadata_audit_passed'] is False
    assert report['requests'][1]['metadata_audit_passed'] is True
    assert (directory/'P60484_history.json').read_bytes() == b''
    assert (directory/'P23443_history.json').read_bytes() == body('P23443')


def test_scope_violation_stops_second_parent_but_keeps_received_body(tmp_path):
    calls = []
    raw = b'{"results":[],"content":"FORBIDDEN MOCK"}'
    def opener(request, timeout):
        calls.append(request.full_url); return Response(raw, request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert len(calls) == 1 and report['failure']['code'] == 'UNEXPECTED_CONTENT'
    assert report['requests'][1]['attempted'] is False
    assert (directory/'P60484_history.json').read_bytes() == raw
    assert (directory/'P23443_history.json').read_bytes() == b''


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
    assert (directory/'P60484_history.json').read_bytes() == raw
    assert report['requests'][1]['metadata_audit_passed'] is True


def test_incomplete_read_partial_bytes_are_saved_before_failure(tmp_path):
    calls = []
    def opener(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            return Response(b'prefix', request.full_url, fail_after=1,
                exception=http.client.IncompleteRead(b' tail', 12))
        return Response(body('P23443'), request.full_url)
    directory, report = inspect_fake(tmp_path, opener)
    assert (directory/'P60484_history.json').read_bytes() == b'prefix tail'
    assert report['requests'][0]['received_bytes'] == len(b'prefix tail')
    assert report['requests'][0]['failure']['code'] == 'INCOMPLETE_READ'
    assert report['requests'][1]['metadata_audit_passed'] is True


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
    assert (directory/'P60484_history.json').read_bytes() == body()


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
    assert (directory/'P60484_history.json').read_bytes() == b''
    assert report['requests'][1]['metadata_audit_passed'] is True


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
    assert responses[0].payload.tell() == 0 and (directory/'P60484_history.json').read_bytes() == b''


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
    assert (directory/'P60484_history.json').read_bytes() == b''
    assert report['requests'][1]['metadata_audit_passed'] is True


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
