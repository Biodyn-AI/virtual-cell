"""Manufactured packages and transports only; no study files are opened."""
import hashlib
import importlib.util
import io
from pathlib import Path
import zipfile
import http.client

import pytest

SOURCE = Path(__file__).resolve().parents[1]/'scripts/inspect_hipsc_workbooks_v1.py'
SPEC = importlib.util.spec_from_file_location('hipsc_workbook_fixture', SOURCE)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)

NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
DOCREL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def workbook(*, rows=None, strings=None, extras=None, relations=None):
    rows = rows or '<row r="4"><c r="A4" t="s"><v>0</v></c><c r="B4" s="1"><f>1+1</f><v>2.00</v></c><c r="C4" t="inlineStr"><is><t> unit </t></is></c></row>'
    strings = strings or '<si><t>Protein ID</t></si>'
    parts = {
        '[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/></Types>',
        'xl/workbook.xml': f'<workbook xmlns="{NS}" xmlns:r="{DOCREL}"><sheets><sheet name="Neutral" sheetId="1" r:id="rId1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': relations or f'<Relationships xmlns="{REL}"><Relationship Id="rId1" Type="{DOCREL}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        'xl/sharedStrings.xml': f'<sst xmlns="{NS}">{strings}</sst>',
        'xl/styles.xml': f'<styleSheet xmlns="{NS}"><numFmts><numFmt numFmtId="164" formatCode="0.00"/></numFmts><cellXfs><xf numFmtId="0"/><xf numFmtId="164"/></cellXfs></styleSheet>',
        'xl/worksheets/sheet1.xml': f'<worksheet xmlns="{NS}"><dimension ref="A4:C4"/><sheetData>{rows}</sheetData></worksheet>',
        'docProps/core.xml': '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Synthetic only</dc:title></cp:coreProperties>',
    }
    parts.update(extras or {})
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name, text in parts.items(): archive.writestr(name, text)
    return stream.getvalue()


def test_metadata_and_lexical_preview_do_not_evaluate_formulas():
    result = worker.explore_workbook(workbook())
    assert result['CRC_checked_all_members'] is True
    sheet = result['sheets'][0]
    assert sheet['name']['value'] == 'Neutral'
    assert sheet['preview_rows'][0]['address'] == '4'
    cells = sheet['preview_rows'][0]['cells']
    assert [c['value']['value'] for c in cells] == ['Protein ID', '2.00', ' unit ']
    assert cells[1]['formula_present'] is True and cells[1]['cached_value_present'] is True
    assert 'formula_text' not in cells[1]
    assert result['styles']['cell_formats'][1]['numFmtId'] == '164'
    assert result['formulas_evaluated'] is False and result['table_identity_assigned'] is False


def test_stored_row_order_is_not_assumed_to_be_excel_rows_one_to_eight():
    rows = ''.join(f'<row r="{100+i}"><c r="A{100+i}"><v>{i}.0</v></c></row>' for i in range(10))
    sheet = worker.explore_workbook(workbook(rows=rows))['sheets'][0]
    assert [r['address'] for r in sheet['preview_rows']] == [str(100+i) for i in range(8)]
    assert sheet['stored_rows'] == 10 and sheet['truncation']['rows'] is True


def test_first_sixteen_columns_preserve_missing_positions_and_omit_later_cells():
    rows = '<row r="1"><c r="P1"><v>001</v></c><c r="Q1"><v>999</v></c></row>'
    sheet = worker.explore_workbook(workbook(rows=rows))['sheets'][0]
    assert [c['address'] for c in sheet['preview_rows'][0]['cells']] == ['P1']
    assert sheet['preview_rows'][0]['cells'][0]['value']['value'] == '001'
    assert sheet['truncation']['columns'] is True


def test_rich_shared_and_inline_strings_preserve_spaces_without_phonetics():
    strings = '<si><r><t> A </t></r><r><t>B</t></r><rPh><t>not displayed</t></rPh></si>'
    result = worker.explore_workbook(workbook(strings=strings))
    assert result['sheets'][0]['preview_rows'][0]['cells'][0]['value']['value'] == ' A B'


def test_preview_byte_caps_are_utf8_and_deterministic():
    rows = '<row r="1">'+''.join(f'<c r="{chr(65+i)}1" t="inlineStr"><is><t>{"é"*1000}</t></is></c>' for i in range(16))+'</row>'
    result = worker.explore_workbook(workbook(rows=rows))
    assert result['preview_totals']['utf8_bytes_exported'] <= 4096
    assert result['preview_totals']['cells_exported'] == 16
    assert result['sheets'][0]['truncation']['utf8_bytes'] is True
    first = result['sheets'][0]['preview_rows'][0]['cells'][0]['value']
    assert len(first['value'].encode()) == 512 and first['utf8_bytes'] == 2000
    assert first['sha256'] == hashlib.sha256(('é'*1000).encode()).hexdigest()


def test_expansion_budget_is_shared_across_objects():
    payload = workbook(); first = worker.explore_workbook(payload)
    budget = {'remaining': first['expanded_bytes']}
    worker.explore_workbook(payload, expansion_budget=budget)
    assert budget['remaining'] == 0
    with pytest.raises(ValueError, match='EXPANSION_CAP'): worker.explore_workbook(payload, expansion_budget=budget)


@pytest.mark.parametrize('name', ['../outside', '/absolute', 'xl\\evil.xml', 'xl/../evil.xml', 'xl/vbaProject.bin'])
def test_unsafe_or_macro_package_members_are_rejected(name):
    with pytest.raises(ValueError): worker.explore_workbook(workbook(extras={name: 'opaque'}))


def test_duplicate_names_and_bad_crc_are_not_repaired():
    payload = workbook(); stream = io.BytesIO(payload)
    with zipfile.ZipFile(stream, 'a') as archive:
        with pytest.warns(UserWarning): archive.writestr('xl/sharedStrings.xml', 'duplicate')
    with pytest.raises(ValueError, match='DUPLICATE'): worker.explore_workbook(stream.getvalue())
    corrupt = payload.replace(b'Protein ID', b'Protein XX', 1)
    with pytest.raises(ValueError, match='CRC'): worker.explore_workbook(corrupt)


@pytest.mark.parametrize('xml', ['<!DOCTYPE worksheet [<!ENTITY x "bad">]><worksheet/>', '<!ENTITY x "bad"><worksheet/>', '<wrong/>'])
def test_selected_xml_rejects_dtd_entities_and_wrong_namespace(xml):
    with pytest.raises(ValueError): worker.explore_workbook(workbook(extras={'xl/worksheets/sheet1.xml': xml}))


def test_external_worksheet_is_never_followed():
    rel = f'<Relationships xmlns="{REL}"><Relationship Id="rId1" Type="{DOCREL}/worksheet" Target="https://example.invalid/sheet.xml" TargetMode="External"/></Relationships>'
    with pytest.raises(ValueError, match='EXTERNAL_SHEET'): worker.explore_workbook(workbook(relations=rel))


def test_missing_shared_string_and_duplicate_cell_address_fail_closed():
    for rows in ('<row r="1"><c r="A1" t="s"><v>100</v></c></row>', '<row r="1"><c r="A1"><v>1</v></c><c r="A1"><v>2</v></c></row>'):
        with pytest.raises(ValueError): worker.explore_workbook(workbook(rows=rows))


class Response:
    def __init__(self, body, *, headers=None, status=200, error=None, close_error=None):
        self.body, self.headers, self.status = body, headers or {}, status
        self.error, self.close_error = error, close_error
    def read(self, amount):
        if self.error:
            error, self.error = self.error, None
            raise error
        block, self.body = self.body[:amount], self.body[amount:]
        return block
    def geturl(self): return 'https://example.invalid/object.xlsx'
    def close(self):
        if self.close_error: raise self.close_error


SPECIFICATION = {'name': 'object_mmc2.xlsx', 'url': 'https://example.invalid/object.xlsx', 'expected_bytes': 2}


def test_capture_accepts_absent_length_but_retains_bad_header_or_status_body(tmp_path):
    good = worker.capture_object(SPECIFICATION, tmp_path/'a.xlsx', opener=lambda request, timeout: Response(b'ab'))
    assert good['passed'] is True and good['received_bytes'] == 2
    bad = worker.capture_object(SPECIFICATION, tmp_path/'b.xlsx', opener=lambda request, timeout: Response(b'ab', headers={'Content-Length': '9'}, status=404))
    assert bad['passed'] is False and (tmp_path/'b.xlsx').read_bytes() == b'ab'
    assert bad['status'] == 404 and bad['headers']['content-length'] == ['9']


def test_capture_retains_exactly_one_oversize_sentinel(tmp_path):
    report = worker.capture_object(SPECIFICATION, tmp_path/'raw.xlsx', opener=lambda request, timeout: Response(b'abcdef'))
    assert report['passed'] is False and report['received_bytes'] == 3
    assert (tmp_path/'raw.xlsx').read_bytes() == b'abc'
    assert report['failure']['code'] == 'RESPONSE_SIZE'


def test_incomplete_read_prefix_is_retained_and_oversized_partial_is_rejected_before_write(tmp_path):
    for name, partial, expected in [('valid', b'ab', b'ab'), ('invalid', b'abcd', b'')]:
        report = worker.capture_object(SPECIFICATION, tmp_path/name, opener=lambda request, timeout, p=partial: Response(b'', error=http.client.IncompleteRead(p, 4)))
        assert report['passed'] is False and (tmp_path/name).read_bytes() == expected


def test_close_error_prevents_success_and_does_not_mask_primary_scope_error(tmp_path):
    close_only = worker.capture_object(SPECIFICATION, tmp_path/'a', opener=lambda request, timeout: Response(b'ab', close_error=OSError('close')))
    assert close_only['passed'] is False
    def scope(): raise worker.ScopeError('RESOURCE_SCOPE')
    both = worker.capture_object(SPECIFICATION, tmp_path/'b', opener=lambda request, timeout: Response(b'ab', close_error=OSError('close')), guard=scope)
    assert both['failure']['code'] == 'RESOURCE_SCOPE' and both['stop_further_requests'] is True


def test_fixed_profile_has_neutral_routes_and_no_actual_activation():
    contract = worker.contracts()
    assert [s['name'] for s in contract['objects']] == ['object_mmc2.xlsx', 'object_mmc3.xlsx']
    assert [s['expected_bytes'] for s in contract['objects']] == [1493881, 183397]
    assert all('/Files/mmc' in s['url'] for s in contract['objects'])
    assert contract['table_identity_assigned'] is False
    assert worker.PRIVATE.as_posix() == '/home/ubuntu/.cache/vhcell-hipsc-workbook-exploration-v1'
    assert len(worker.PHASE_FILES) == 12 and len(worker.INPUTS) == 6


def test_two_independent_captures_are_preserved_before_zip_assessment(tmp_path):
    good = workbook(); bad = good.replace(b'Protein ID', b'Protein XX', 1)
    specs = [{**SPECIFICATION, 'name': name, 'expected_bytes': len(body)}
        for name, body in [('object_mmc2.xlsx', bad), ('object_mmc3.xlsx', good)]]
    bodies = iter((bad, good)); calls = []
    def opened(request, timeout): calls.append(request.full_url); return Response(next(bodies))
    result = worker.inspect_sources(tmp_path, specifications=specs, opener=opened)
    assert len(calls) == 2 and result['passed'] is False
    assert (tmp_path/'object_mmc2.xlsx').read_bytes() == bad
    assert result['workbooks']['object_mmc2.xlsx']['passed'] is False
    assert result['workbooks']['object_mmc3.xlsx']['passed'] is True
    assert result['exploration_file']['sha256'] == worker.digest(tmp_path/'exploration.json')


def test_transport_failure_keeps_empty_prefix_and_attempts_other_object(tmp_path):
    good = workbook(); calls = []
    specs = [{**SPECIFICATION, 'name': name, 'expected_bytes': len(good)}
        for name in ('object_mmc2.xlsx', 'object_mmc3.xlsx')]
    def opened(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1: raise TimeoutError('manufactured')
        return Response(good)
    result = worker.inspect_sources(tmp_path, specifications=specs, opener=opened)
    assert len(calls) == 2 and result['passed'] is False
    assert (tmp_path/'object_mmc2.xlsx').read_bytes() == b''
    assert result['workbooks']['object_mmc3.xlsx']['passed'] is True


def test_scope_guard_stops_further_requests_without_inventing_missing_raw(tmp_path):
    calls = []
    def opened(request, timeout): calls.append(request.full_url); return Response(b'ab')
    def guard(): raise worker.ScopeError('RESOURCE_SCOPE')
    result = worker.inspect_sources(tmp_path, opener=opened, guard=guard)
    assert len(calls) == 1 and result['passed'] is False
    assert not (tmp_path/'object_mmc3.xlsx').exists()


def test_partial_inventory_prefix_is_in_actual_failure_snapshot(tmp_path, monkeypatch):
    raw = tmp_path/'object_mmc2.xlsx'; raw.write_bytes(b'ab'); raw.chmod(0o600)
    original = worker.write_private
    def partial(path, payload, cap):
        if path.name == 'inventory.json':
            path.write_bytes(b'{"partial'); path.chmod(0o600); raise OSError('inventory write')
        return original(path, payload, cap)
    monkeypatch.setattr(worker, 'write_private', partial)
    result = {'passed': False, 'failure': {'code': 'fixture'}, 'captures': [], 'workbooks': {}}
    worker.finish_inventory(tmp_path, result)
    assert result['inventory_finalized'] is False
    assert result['private_journal']['files']['inventory.json']['bytes'] == 9


def test_public_cap_failure_preserves_private_provenance_and_no_preview_subset():
    report = {'schema': 'hipsc_workbook_exploration_result_v1', 'passed': True, 'failure': None,
        'private_journal': {'files': {'exploration.json': {'bytes': 123, 'sha256': '1'*64}}},
        'workbooks': {'object_mmc2.xlsx': {'text': 'x'*100000}}, 'captures': []}
    bounded = worker.bounded_result(report)
    assert bounded['passed'] is False and bounded['failure']['code'] == 'RESULT_CAP'
    assert 'workbooks' not in bounded and bounded['private_journal'] == report['private_journal']
    assert len(worker.encoded(bounded)) <= 98304


def test_misplaced_stored_rows_are_rejected_instead_of_silently_previewed():
    sheet = f'<worksheet xmlns="{NS}"><sheetData/><row r="1"><c r="A1"><v>wrong</v></c></row></worksheet>'
    with pytest.raises(ValueError, match='ROW_POSITION'):
        worker.explore_workbook(workbook(extras={'xl/worksheets/sheet1.xml': sheet}))


def test_non_utf8_xml_declaration_is_not_silently_reinterpreted():
    sheet = f'<?xml version="1.0" encoding="ISO-8859-1"?><worksheet xmlns="{NS}"><sheetData/></worksheet>'
    with pytest.raises(ValueError, match='XML_ENCODING'):
        worker.explore_workbook(workbook(extras={'xl/worksheets/sheet1.xml': sheet}))


def test_partial_exploration_write_keeps_completed_capture_ledger(tmp_path, monkeypatch):
    body = workbook()
    specs = [{**SPECIFICATION, 'name': name, 'expected_bytes': len(body)}
        for name in ('object_mmc2.xlsx', 'object_mmc3.xlsx')]
    def partial(path, payload, cap):
        path.write_bytes(payload[:11]); path.chmod(0o600)
        raise OSError('manufactured exploration short write')
    monkeypatch.setattr(worker, 'write_private', partial)
    report = worker.inspect_sources(tmp_path, specifications=specs,
        opener=lambda request, timeout: Response(body))
    assert report['passed'] is False and len(report['captures']) == 2
    assert all(row['passed'] for row in report['captures'])
    assert report['exploration_file_failure']['code'] == 'EXPLORATION_WRITE_FAILURE'
    assert (tmp_path/'exploration.json').stat().st_size == 11
