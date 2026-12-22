"""Transport and execution gates tested without an official request."""
import hashlib
import http.client
import importlib.util
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('batch_encoding_worker', ROOT/'scripts/run_cytoplasmic_encoding_v1.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


class Response(io.BytesIO):
    status = 200
    headers = {}
    def geturl(self):
        return worker.URL


def test_response_prefix_sentinel_and_exact_body_are_saved():
    for payload, complete in [(b'abcdef', True), (b'x'*33, False)]:
        sink = io.BytesIO()
        body, meta = worker.read_response(Response(payload), sink, limit=32)
        assert sink.getvalue() == body == payload
        assert meta['body_complete'] is complete and meta['body_sha256'] == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize('error', [TimeoutError('manufactured'), http.client.IncompleteRead(b'de', 5)])
def test_every_received_prefix_survives_failed_reads(error):
    class Broken:
        status = 200; headers = {}; calls = 0
        def geturl(self):
            return worker.URL
        def read(self, size):
            self.calls += 1
            if self.calls == 1:
                return b'abc'
            raise error
    sink = io.BytesIO(); body, meta = worker.read_response(Broken(), sink, limit=32)
    assert sink.getvalue() == body == (b'abcde' if isinstance(error, http.client.IncompleteRead) else b'abc')
    assert meta['body_complete'] is False and meta['read_error'] == type(error).__name__


def test_http_error_body_is_preserved_but_not_accepted_or_redirected():
    response = Response(b'official error body'); response.status = 429
    sink = io.BytesIO(); body, meta = worker.read_response(response, sink, limit=32)
    assert body == sink.getvalue() == b'official error body' and meta['status'] == 429
    with pytest.raises(ValueError):
        worker.require_http(meta)
    assert worker.NoRedirect().redirect_request(None, None, 302, '', {}, 'https://example.org') is None


def test_nonidentity_or_incomplete_response_rejects():
    response = Response(b'ok'); response.headers = {'Content-Encoding': 'gzip'}
    _, meta = worker.read_response(response, io.BytesIO(), limit=32)
    with pytest.raises(ValueError):
        worker.require_http(meta)
    response = Response(b'ok'); response.headers = {'Content-Length': '100'}
    _, meta = worker.read_response(response, io.BytesIO(), limit=32)
    with pytest.raises(ValueError):
        worker.require_http(meta)


def test_contract_selection_and_prepare_have_no_http_side_effect(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No network in contracts/plan validation')
    monkeypatch.setattr(worker.urllib.request, 'build_opener', forbidden)
    selected = worker.contracts()
    assert len(selected) == 36 and len({r['RNA_accession'] for r in selected}) == 36
    plan = {**worker.profile_contract(), 'status': 'DRAFT', 'contracts': selected,
            'input_sha256': dict.fromkeys(worker.INPUTS, 'a'*64), 'approval_sha256': {},
            'phase_files': [worker.RUN_DIRECTORY+'/manifest.json', worker.RUN_DIRECTORY+'/summary.json']}
    worker.require_plan(plan, frozen=False)
    with pytest.raises(ValueError):
        worker.require_plan(plan)
    plan['status'] = 'FROZEN'
    with pytest.raises(ValueError):
        worker.require_plan(plan)
    plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'b'*64)
    worker.require_plan(plan)
    plan['contracts'][0]['protein_accession'] = 'NP_999999.1'
    with pytest.raises(ValueError):
        worker.require_plan(plan)
