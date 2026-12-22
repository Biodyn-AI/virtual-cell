"""Manufactured transport/checksum/lexical handoff tests; no actual requests."""
import hashlib
import importlib.util
import io
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('new_turnover_wrapper', ROOT/'scripts/inspect_hipsc_turnover_table_v1.py')
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class Reply:
    status = 200
    def __init__(self, payload, url='https://fixture.invalid/table.xlsx', kind='binary/octet-stream', close_error=False):
        self.payload = payload; self.offset = 0; self.url = url; self.close_error = close_error
        self.headers = {'Content-Type': kind, 'Content-Length': str(len(payload))}
    def geturl(self): return self.url
    def read(self, amount):
        block = self.payload[self.offset:self.offset+amount]; self.offset += len(block); return block
    def close(self):
        if self.close_error: raise OSError('CLOSE_FAILED')


def descriptor(payload):
    return {'name': 'object_mmc5.xlsx', 'url': 'https://fixture.invalid/table.xlsx',
            'expected_bytes': len(payload), 'expected_md5': hashlib.md5(payload).hexdigest()}


def opener_for(reply, calls):
    def opener(request, timeout):
        calls.append(request.full_url)
        assert request.get_header('Accept-encoding') == 'identity'
        assert timeout == 20
        return reply
    return opener


def tiny_book():
    namespace = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    relationships = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    members = {'[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        'xl/workbook.xml': '<workbook xmlns="'+namespace+'" xmlns:r="'+relationships+'"><sheets><sheet name="Fixture" sheetId="1" r:id="s1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="s1" Type="'+relationships+'/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        'xl/worksheets/sheet1.xml': '<worksheet xmlns="'+namespace+'"><sheetData><row r="20"><c r="A20"><v>001.2500</v></c><c r="B20"><f>1+1</f></c></row></sheetData></worksheet>'}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as package:
        for name, value in members.items(): package.writestr(name, value)
    return stream.getvalue()


def test_checksum_mismatch_prevents_any_parser_call_and_retains_raw(tmp_path):
    payload = b'opaque-source'; contract = {**descriptor(payload), 'expected_md5': '0'*32}; calls = []
    def forbidden(*args, **kwargs): raise AssertionError('parser called before matching MD5')
    report = w.inspect_object(tmp_path, specification=contract,
        opener=opener_for(Reply(payload), calls), explorer=forbidden)
    assert report['passed'] is False and report['preview'] is None
    assert report['source_checksum']['matched'] is False
    assert report['failure']['code'] == 'SOURCE_CHECKSUM'
    assert calls == [contract['url']] and (tmp_path/contract['name']).read_bytes() == payload


def test_successful_checksum_calls_frozen_lexical_helper_only(tmp_path):
    payload = tiny_book(); calls = []
    report = w.inspect_object(tmp_path, specification=descriptor(payload),
        opener=opener_for(Reply(payload), calls))
    assert report['passed'] is True and report['source_checksum']['matched'] is True
    cells = report['preview']['sheets'][0]['preview_rows'][0]['cells']
    assert cells[0]['value']['value'] == '001.2500'
    assert cells[1]['formula_present'] is True and cells[1]['cached_value_present'] is False
    assert report['preview']['formulas_evaluated'] is False and len(calls) == 1


@pytest.mark.parametrize('kind,accepted', [('binary/octet-stream', True), ('application/octet-stream', True),
    ('application/zip', True), ('application/x-executable', False)])
def test_explicit_MIME_allowlist_preserves_failed_response(tmp_path, kind, accepted):
    payload = b'bytes'; contract = descriptor(payload); calls = []
    capture = w.capture_object(contract, tmp_path/'object_mmc5.xlsx',
        opener=opener_for(Reply(payload, kind=kind), calls))
    assert capture['passed'] is accepted and len(calls) == 1
    assert (tmp_path/'object_mmc5.xlsx').read_bytes() == payload


def test_chunk_bigger_than_requested_is_rejected_before_write(tmp_path):
    class Oversized(Reply):
        def read(self, amount): return b'x'*(amount+1)
    capture = w.capture_object(descriptor(b'abc'), tmp_path/'object_mmc5.xlsx',
        opener=opener_for(Oversized(b'abc'), []))
    assert capture['passed'] is False and capture['received_bytes'] == 0
    assert (tmp_path/'object_mmc5.xlsx').read_bytes() == b''


def test_changed_final_URL_and_late_close_failure_cannot_promote(tmp_path):
    for index, reply in enumerate((Reply(b'abc', url='https://fixture.invalid/redirect'), Reply(b'abc', close_error=True))):
        path = tmp_path/str(index)
        capture = w.capture_object(descriptor(b'abc'), path, opener=opener_for(reply, []))
        assert capture['passed'] is False and capture['failure'] is not None and path.read_bytes() == b'abc'


def test_overlong_body_retains_only_expected_plus_one_sentinel(tmp_path):
    capture = w.capture_object(descriptor(b'abc'), tmp_path/'object_mmc5.xlsx',
        opener=opener_for(Reply(b'abcEXCESS'), []))
    assert capture['passed'] is False and capture['received_bytes'] == 4 and capture['EOF_observed'] is False
    assert (tmp_path/'object_mmc5.xlsx').read_bytes() == b'abcE'


def test_partial_inventory_write_is_retained_without_finalization(tmp_path, monkeypatch):
    def broken_write(path, payload, cap):
        path.write_bytes(b'{"schema":'); path.chmod(0o600)
        raise OSError('SHORT_INVENTORY_WRITE')
    monkeypatch.setattr(w, 'write_private', broken_write)
    report = {'passed': False, 'failure': {'code': 'EARLIER_FAILURE'}, 'capture': None, 'source_checksum': None}
    plan = {'input_sha256': {}, 'metadata_contract_sha256': 'a'*64}
    w.finish_inventory(tmp_path.resolve(), report, plan, 'b'*64)
    assert report['inventory_finalized'] is False and report['passed'] is False
    assert report['private_journal']['files']['inventory.json']['bytes'] == 10
    assert report['failure']['code'] == 'EARLIER_FAILURE'


def test_public_cap_drops_entire_preview_and_keeps_late_failure():
    report = {'passed': False, 'failure': {'code': 'LATE'}, 'preview': {'text': 'X'*50000},
              'final_check_failure': {'code': 'RESOURCE_LIMIT'}, 'source_checksum': {'matched': True}}
    bounded = w.bounded_result(report)
    assert len(w.encoded(bounded)) <= 49152 and bounded['preview'] is None
    assert bounded['passed'] is False and bounded['failure']['code'] == 'RESULT_CAP'
    assert bounded['final_check_failure']['code'] == 'RESOURCE_LIMIT'
