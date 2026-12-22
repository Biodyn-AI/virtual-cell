"""Manufactured selected cells and exact arithmetic; no actual source workbook."""
import importlib.util
import io
from pathlib import Path
import zipfile
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('turnover_census', ROOT/'scripts/inspect_hipsc_turnover_census_v1.py')
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def record(index, k='0.1', copies='100', length='10', mw='200', gene='G', accession='P'):
    values = [gene, accession, k, '-0.5', copies, mw, length]
    row = {'row': index, 'values': values, 'types': ['str']*2+['n']*5,
           'formula_mask': 0, 'cache_mask': 127, 'issues': []}
    row['issues'] = w.row_issues(row)
    return row


def workbook(rows, header=None):
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    header = header or w.HEADER
    cells = ''.join('<c r="'+chr(65+i)+'1" t="inlineStr"><is><t>'+name+'</t></is></c>' for i, name in enumerate(header))
    body = '<row r="1">'+cells+'</row>'
    for row in rows:
        cells = ''.join('<c r="'+chr(65+column)+str(row['row'])+'" t="inlineStr"><is><t>'+value+'</t></is></c>'
            for column, value in zip(w.SELECTED_COLUMNS, row['values']) if value is not None)
        body += '<row r="'+str(row['row'])+'">'+cells+'</row>'
    members = {'[Content_Types].xml': '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        'xl/workbook.xml': '<workbook xmlns="'+ns+'" xmlns:r="'+rel+'"><sheets><sheet name="Table S4" sheetId="1" r:id="s1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="s1" Type="'+rel+'/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        'xl/worksheets/sheet1.xml': '<worksheet xmlns="'+ns+'"><dimension ref="A1:K'+str(len(rows)+1)+'"/><sheetData>'+body+'</sheetData></worksheet>'}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as package:
        for name, value in members.items(): package.writestr(name, value)
    return stream.getvalue()


def test_exact_decimal_grammar_and_issue_priority():
    assert w.numeric_value('1.25E-3', 'n', False) == (Fraction(1, 800), None)
    assert w.numeric_value('-0', 'str', False) == (Fraction(0), None)
    for token in (' NaN', 'NaN', 'Inf', '1.0 ', '1,000'):
        assert w.numeric_value(token, 'n', False)[0] is None
    assert w.numeric_value('1', 'b', False)[1] == 'unsupported_numeric_type'
    assert w.numeric_value(None, None, True)[1] == 'formula_present'
    assert w.numeric_value('1e1001', 'n', False)[1] == 'numeric_lexical_budget'


def test_full_row_products_exact_no_favorable_subset_or_quality_cutoff():
    rows = [record(2, '0.1', '100'), record(3, '0.2', '200', gene='G2', accession='P2')]
    summary = w.summarize(rows)
    assert summary['row_weighted_products']['N_times_k']['sum'] == '50'
    assert summary['row_weighted_products']['N_times_k_times_reported_Length']['sum'] == '500'
    assert summary['numeric_stats']['Protein_R2']['minimum'] == '-1/2'
    assert summary['numeric_stats']['Protein_R2']['outside_unit_interval_rows'] == 2
    assert summary['biological_adoption'] is False
    rows[1]['values'][2] = 'NaN'; rows[1]['issues'] = w.row_issues(rows[1])
    summary = w.summarize(rows)
    assert summary['numeric_stats']['Protein_k']['sum'] is None
    assert summary['row_weighted_products']['N_times_k']['sum'] is None
    assert summary['row_weighted_products']['N_times_k']['valid_rows'] == 1


def test_literal_duplicate_audit_retains_all_rows_and_group_strings():
    rows = [record(2, gene='G;G2', accession='P;P2'), record(3, gene='G;G2', accession='P;P2')]
    summary = w.summarize(rows)
    assert summary['literal_identity_audit']['duplicate_complete_value_rows'] == 1
    assert summary['literal_identity_audit']['duplicate_UniProt_rows'] == 1
    assert summary['rows'] == 2 and summary['row_weighted_products']['N_times_k']['sum'] == '20'
    assert rows[0]['values'][0] == 'G;G2'


def test_projection_full_header_and_rows_only_selected_fields():
    rows = [record(2), record(3, gene='G2', accession='P2')]
    projected = list(w.project_rows(workbook(rows), expected_rows=2))
    assert [row['row'] for row in projected] == [2, 3]
    assert projected[0]['values'] == rows[0]['values']
    assert len(projected[0]['types']) == 7
    with pytest.raises(ValueError): list(w.project_rows(workbook(rows, ['wrong']+w.HEADER[1:]), expected_rows=2))
    with pytest.raises(ValueError): list(w.project_rows(workbook(rows), expected_rows=3))


def test_growth_diagnostic_ambiguity_is_unmatched_and_never_subtracts():
    reference = w.growth_references()['ln2_decimal_precision80']
    with localcontext() as context:
        context.prec = 80
        near = str(Decimal(reference)/24)
    rows = [record(2, '0'), record(3, near), record(4, '1')]
    summary = w.summarize(rows)
    growth = summary['unmatched_growth_sensitivity']
    assert growth['counts']['24'] == dict(below_band=1,near_boundary=1,above_band=1,invalid_k=0)
    assert growth['growth_context_matched'] is False and growth['rate_subtraction_performed'] is False
    assert summary['row_weighted_products']['N_times_k']['physical_adoption'] is False


def test_manufactured_full1931_row_storage_forecast():
    total = 0
    for index in range(2,1933):
        row = record(index,k='1.234567890123456E-02',copies='123456789.123456789',
            length='12345',mw='123456.123456789',gene='SYNTHETIC_GENE_NAME_WITH_LONG_LITERAL_GROUP',
            accession='SYNTHETIC_UNIPROT_ACCESSION_LITERAL;SECOND_ID')
        total += len(w.encoded(row))
    assert total <= 1048576
    assert total+65536+16384 < 2097152


def test_selected_formula_and_empty_numeric_tokens_remain_full_rows():
    row = record(2)
    row['formula_mask'] |= 1<<2
    row['values'][4] = ''
    row['issues'] = w.row_issues(row)
    summary = w.summarize([row])
    assert row['issues'] == [[2,'formula_present'],[4,'empty_token']]
    assert summary['rows'] == 1 and summary['row_weighted_products']['N_times_k']['sum'] is None


def test_completed_prefix_is_saved_before_later_row_failure(tmp_path, monkeypatch):
    first = record(2)
    def broken_projection(payload):
        yield first
        raise ValueError('LATER_ROW_FAILURE')
    monkeypatch.setattr(w,'project_rows',broken_projection)
    progress = {'rows_written':0}
    path = tmp_path/'selected_rows.jsonl'
    with pytest.raises(ValueError): w.collect_rows(b'fixture',path,progress)
    assert progress['rows_written'] == 1 and path.read_bytes() == w.encoded(first)


def test_private_inventory_partial_write_preserves_false_prefix(tmp_path, monkeypatch):
    directory = tmp_path.resolve()
    monkeypatch.setattr(w,'PRIVATE',directory)
    def failed_write(path,payload,cap):
        path.write_bytes(b'{"schema":'); path.chmod(0o600)
        raise OSError('SHORT_WRITE')
    monkeypatch.setattr(w,'write_private',failed_write)
    report = {'passed':False,'failure':{'code':'EARLIER'},'rows_written':0,'census_completed':False,'summary':None}
    w.finish_inventory(report,{'input_sha256':{},'metadata_contract_sha256':'a'*64},'b'*64)
    assert report['inventory_finalized'] is False and report['passed'] is False
    assert report['private_journal']['files']['inventory.json']['bytes'] == 10
    assert report['failure']['code'] == 'EARLIER'
