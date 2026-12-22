"""Synthetic transport/run gates only; real contracts and HTTP stay inactive."""
from contextlib import ExitStack
import hashlib
import http.client
import importlib.util
import io
import json
from pathlib import Path
from unittest.mock import patch
import urllib.parse

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('shared_encoding_worker_fixture', ROOT/'scripts/run_shared_stock_encoding_v2.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


class Response(io.BytesIO):
    status = 200
    headers = {}
    def geturl(self): return worker.URL


def plan_fixture(metadata_sha='a'*64):
    return {**worker.profile_contract(), 'status': 'DRAFT', 'metadata_contract_sha256': metadata_sha,
        'input_sha256': dict.fromkeys(worker.INPUTS, 'a'*64), 'approval_sha256': {},
        'phase_files': [worker.RUN_DIRECTORY+'/manifest.json', worker.RUN_DIRECTORY+'/summary.json']}


def test_profile_and_DRAFT_validation_never_activate_inputs_or_network(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('Actual input/network activation forbidden')
    monkeypatch.setattr(worker, 'contracts', forbidden)
    monkeypatch.setattr(worker.urllib.request, 'build_opener', forbidden)
    plan = plan_fixture(); worker.require_plan(plan, frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)
    plan['status'] = 'FROZEN'; plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'b'*64)
    worker.require_plan(plan)
    plan['metadata_contract_sha256'] = 'not a digest'
    with pytest.raises(ValueError): worker.require_plan(plan)


def test_request_is_one_exact41_version_whitelist_without_latest_or_extra_record():
    url = urllib.parse.urlsplit(worker.URL); query = urllib.parse.parse_qs(url.query)
    assert url.scheme == 'https' and url.netloc == 'eutils.ncbi.nlm.nih.gov'
    assert query == {'db': ['nuccore'], 'id': [','.join(pair[1] for pair in worker.REFERENCE_PAIRS)],
        'rettype': ['gb'], 'retmode': ['text']}
    assert len(query['id'][0].split(',')) == 41
    assert worker.profile_contract()['source_contract']['maximum_requests'] == 1
    assert worker.profile_contract()['selection_contract']['functional_stock_identity_validated'] is False


def test_body_and_sentinel_are_retained_without_transformation():
    for payload, complete in [(b'ACGT', True), (b'x'*33, False)]:
        sink = io.BytesIO(); returned, meta = worker.read_response(Response(payload), sink, limit=32)
        assert returned == sink.getvalue() == payload
        assert meta['body_complete'] is complete
        assert meta['body_sha256'] == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize('failure', [TimeoutError('synthetic'), http.client.IncompleteRead(b'GT', 10)])
def test_partial_timeout_or_incomplete_read_prefix_is_never_lost(failure):
    class Broken:
        status = 200; headers = {}; calls = 0
        def geturl(self): return worker.URL
        def read(self, size):
            self.calls += 1
            if self.calls == 1: return b'AC'
            raise failure
    sink = io.BytesIO(); body, meta = worker.read_response(Broken(), sink, limit=32)
    assert body == sink.getvalue() == (b'ACGT' if isinstance(failure, http.client.IncompleteRead) else b'AC')
    assert meta['body_complete'] is False and meta['read_error'] == type(failure).__name__


@pytest.mark.parametrize('mutation', ['status', 'redirect', 'encoding', 'length', 'incomplete'])
def test_exact_identity_HTTP_required_without_retries(mutation):
    response = Response(b'ACGT'); body, meta = worker.read_response(response, io.BytesIO(), limit=32)
    worker.require_http(meta)
    if mutation == 'status': meta['status'] = 429
    elif mutation == 'redirect': meta['final_URL'] = worker.URL+'&extra=1'
    elif mutation == 'encoding': meta['headers']['Content-Encoding'] = 'gzip'
    elif mutation == 'length': meta['headers']['Content-Length'] = '99'
    else: meta['body_complete'] = False
    with pytest.raises(ValueError): worker.require_http(meta)
    assert worker.transport_tools().NoRedirect().redirect_request(None, None, 302, '', {}, 'https://example.org') is None


def test_compact_batch_retains_CDS_evidence_and_failures_without_duplicate_counts():
    contracts = [{'RNA_accession': 'NM_1.1', 'AA_counts': {'A': 3}, 'protein_sha256': 'a'*64},
        {'RNA_accession': 'NM_2.1', 'AA_counts': {'G': 4}, 'protein_sha256': 'b'*64}]
    batch = {'passed': False, 'batch_failures': [], 'records': {
        'NM_1.1': {'passed': True, 'facts': {**contracts[0], 'CDS_including_stop_1based': [1, 12], 'coding_DNA_sha256': 'c'*64}},
        'NM_2.1': {'passed': False, 'failure': 'synthetic wrong CDS'}}}
    compact = worker.compact_batch(batch, contracts)
    assert compact['passed'] is False and compact['records']['NM_2.1']['failure'] == 'synthetic wrong CDS'
    first = compact['records']['NM_1.1']
    assert first['facts'] == {'CDS_including_stop_1based': [1, 12], 'coding_DNA_sha256': 'c'*64}
    assert first['reference_contract_sha256'] == worker.contract_digest(contracts[0])


def test_DRAFT_run_rejects_before_contract_or_HTTP_activation(monkeypatch):
    monkeypatch.setattr(worker, 'read', lambda _: plan_fixture())
    monkeypatch.setattr(worker, 'contracts', lambda: pytest.fail('activated actual contracts'))
    monkeypatch.setattr(worker.urllib.request, 'build_opener', lambda *args: pytest.fail('HTTP requested'))
    with pytest.raises(ValueError): worker.run('synthetic.json', 'a'*64)


@pytest.mark.parametrize('failure', ['parse', 'late_floor', 'raw_mutated'])
def test_once_mocked_request_preserves_raw_before_parse_and_bounded_failed_receipt(tmp_path, failure):
    """All biological input loaders are replaced; only a temporary fake body exists."""
    metadata = {'reference_contracts': [{'RNA_accession': nm} for _, nm, _ in worker.REFERENCE_PAIRS],
        'manufactured': True}
    plan = plan_fixture(worker.contract_digest(metadata)); plan['status'] = 'FROZEN'
    plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'b'*64)
    payload = b'manufactured raw body'; attempts = []; checks = []
    class Opener:
        def open(self, request, timeout): attempts.append(request.full_url); return Response(payload)
    def validation(body, references):
        path = tmp_path/'private'/'batch.gb'
        assert path.read_bytes() == payload
        assert path.stat().st_mode & 0o777 == 0o600
        checks.append(True)
        if failure == 'parse': raise ValueError('manufactured parse failure')
        if failure == 'raw_mutated': path.write_bytes(b'manufactured changed bytes')
        return {'passed': True, 'records': {}, 'batch_failures': []}
    calls = []
    accepted_transport = worker.transport_tools()
    def digest(path):
        path = Path(path)
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else 'a'*64
    def resources(*args, **kwargs):
        calls.append(kwargs)
        if failure == 'late_floor' and len(calls) > 1: raise ValueError('manufactured late memory floor')
        return {}
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(worker, ROOT=tmp_path, PRIVATE=tmp_path/'private', RUN_DIRECTORY='run'))
        plan['run_directory'] = 'run'; plan['phase_files'] = ['run/manifest.json', 'run/summary.json']
        for name, replacement in {'read': lambda _: plan, 'require_plan': lambda *args, **kw: None,
            'authenticate': lambda *args: None, 'digest': digest, 'transport_tools': lambda: accepted_transport,
            'authenticate_approvals': lambda *args: None, 'resources': resources,
            'contracts': lambda: metadata, 'validate_body': validation}.items():
            stack.enter_context(patch.object(worker, name, replacement))
        stack.enter_context(patch.object(worker.urllib.request, 'build_opener', return_value=Opener()))
        stack.enter_context(patch.object(worker.os, 'sched_setaffinity'))
        stack.enter_context(patch.object(worker.resource, 'setrlimit'))
        assert worker.run('synthetic.json', 'a'*64) == 1
    result = json.loads((tmp_path/'run'/'summary.json').read_text())
    assert result['passed'] is False and len(attempts) == 1 and checks == [True]
    assert (tmp_path/'private'/'batch.gb').read_bytes() == (b'manufactured changed bytes' if failure == 'raw_mutated' else payload)
    assert result['model_or_rate_or_LP_calls'] == 0
    assert result['functional_stock_identity_validated'] is False
