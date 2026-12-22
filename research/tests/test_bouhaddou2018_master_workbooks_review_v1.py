"""RAM-only independent workbook reader fixtures; no accepted book is opened."""

import importlib.util
import io
import json
from pathlib import Path
import struct
import zipfile

import pytest


ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def reviewer():
    path=ROOT/'code_history/review_bouhaddou2018_master_workbooks_v1.py'
    specification=importlib.util.spec_from_file_location('manufactured_workbook_reviewer',path)
    module=importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def package(rows):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,body in rows:archive.writestr(name,body)
    return stream.getvalue()


def test_all_parts_crc_eof_and_closed_names(reviewer):
    payload=package([('one.xml',b'<one/>'),('opaque.bin',b'opaque\0bytes')])
    assert reviewer.validated_parts(payload)=={'one.xml':b'<one/>','opaque.bin':b'opaque\0bytes'}
    with pytest.raises(ValueError):reviewer.validated_parts(payload+b'trailing')
    with pytest.raises(ValueError):reviewer.validated_parts(package([('../escape',b'x')]))
    with pytest.raises(ValueError):reviewer.validated_parts(package([('same',b'x'),('same',b'y')]))


def test_late_poison_prevents_all_semantic_callbacks(reviewer,monkeypatch):
    payload=bytearray(package([('xl/workbook.xml',b'<book/>'),('last.bin',b'poison')]))
    # The last central CRC is corrupted while the local CRC remains unchanged.
    offset=payload.rfind(b'PK\1\2');crc=struct.unpack_from('<I',payload,offset+16)[0]
    struct.pack_into('<I',payload,offset+16,crc^1)
    calls=[]
    monkeypatch.setattr(reviewer,'xml_root',lambda body:calls.append(body))
    with pytest.raises(ValueError):reviewer.project_book(bytes(payload),'master')
    assert calls==[]


def test_per_member_and_total_bounds_are_rejection_not_truncation(reviewer):
    with pytest.raises(ValueError):reviewer.validated_parts(package([('big',b'x'*(2097152+1))]))
    with pytest.raises(ValueError):reviewer.validated_parts(package([(str(i),b'x') for i in range(129)]))
    with pytest.raises(ValueError):reviewer.validated_parts(package([(str(i),b'x'*2097152) for i in range(5)]))


def test_xml_entities_are_closed(reviewer):
    for body in (b'<!DOCTYPE x [<!ENTITY e "hidden">]><x>&e;</x>',
        b'<!DOCTYPE x SYSTEM "file:///never-read"><x/>'):
        with pytest.raises(ValueError):reviewer.xml_root(body)


NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
RID='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG='http://schemas.openxmlformats.org/package/2006/relationships'


def books(master_cells='',names_cells='',extra_master='',extra_names=''):
    def book(kind,cells,extras):
        labels=('gene','cellparams','tlparams','closed') if kind=='master' else ('Names','another')
        workbook='<workbook xmlns="'+NS+'" xmlns:r="'+RID+'"><sheets>'+''.join(
            '<sheet name="'+label+'" sheetId="'+str(i+1)+'" r:id="r'+str(i+1)+'"/>'
            for i,label in enumerate(labels))+'</sheets><calcPr calcId="7"/></workbook>'
        relations='<Relationships xmlns="'+PKG+'">'+''.join(
            '<Relationship Id="r'+str(i+1)+'" Type="'+RID+'/worksheet" Target="worksheets/sheet'+str(i+1)+'.xml"/>'
            for i in range(len(labels)))+'<Relationship Id="sst" Type="'+RID+'/sharedStrings" Target="sharedStrings.xml"/>'\
            '<Relationship Id="sty" Type="'+RID+'/styles" Target="styles.xml"/></Relationships>'
        rows=[('xl/workbook.xml',workbook.encode()),('xl/_rels/workbook.xml.rels',relations.encode()),
            ('xl/styles.xml',('<styleSheet xmlns="'+NS+'"><numFmts><numFmt numFmtId="201" formatCode="0.000"/>'
                '</numFmts></styleSheet>').encode()),
            ('xl/sharedStrings.xml',('<sst xmlns="'+NS+'"><si><t>UNREFERENCED</t></si><si>'
                '<r><rPr><b/></rPr><t xml:space="preserve"> 001 </t></r><rPh sb="0" eb="1"><t>CLOSED</t></rPh>'
                '<r><t>&amp;tail</t></r></si></sst>').encode())]
        for i,label in enumerate(labels):
            sheet='<worksheet xmlns="'+NS+'"><dimension ref="A1:XFD9"/><sheetFormatPr defaultRowHeight="15"/>'\
                '<cols><col min="1" max="2" width="9"/></cols><sheetData>'
            if i==0:sheet+='<row r="1"><c r="A1" t="inlineStr"><is><t>header</t></is></c></row><row r="3">'+cells+'</row>'
            elif kind=='master' and label=='closed':sheet+='<row r="1"><c r="A1"><v>NEVER</v></c></row>'
            sheet+='</sheetData><mergeCells count="1"><mergeCell ref="A1:B1"/></mergeCells>'+extras+'</worksheet>'
            rows.append(('xl/worksheets/sheet'+str(i+1)+'.xml',sheet.encode()))
        return package(rows)
    return {'master_MCF10A.xlsx':book('master',master_cells,extra_master),'Names.xlsx':book('names',names_cells,extra_names)}


def test_master_literal_presence_types_formula_cache_and_rich_text(reviewer):
    cells='<c r="A3"/><c r="B3"><v/></c><c r="C3" t="e"><v>#N/A</v></c>'\
        '<c r="D3" s="02"><f t="shared" si="1" ref="D3:E3">SUM(A1:A2)&amp;X</f><v>1.00</v></c>'\
        '<c r="E3" t="str"><f t="shared" si="1"/><v>001.00</v></c>'\
        '<c r="F3" t="s"><v>01</v></c><c r="G3" t="inlineStr"><is><r><t> x </t></r><r><t/></r></is></c>'
    payloads=books(master_cells=cells)
    projection=reviewer.project_workbooks(payloads);book=projection['books'][0]
    values=book['sheets'][0]['rows'][1][1]
    assert values[0][1:]==[0,0,0,None,[],None,None]
    assert values[1][4]=='' and values[2][4]=='#N/A'
    assert values[3][4]=='1.00' and values[3][5]==[[{'t':'shared','si':'1','ref':'D3:E3'},'SUM(A1:A2)&X']]
    assert values[4][5]==[[{'t':'shared','si':'1'},'']] and values[4][7]=='001.00'
    assert values[5][4]=='01' and values[5][7]==' 001 &tail'
    assert values[6][7]==' x ' and values[6][6][3][1][3][0][2]==''
    assert [row[0] for row in book['shared_strings']]==[1]
    assert book['shared_strings'][0][1][3][1][3][0][2] is None
    assert book['sheets'][-1]['selected'] is False and book['sheets'][-1]['rows'] is None
    assert book['sheets'][0]['rows'][0][1][0][7]=='header'


def test_names_all_sheets_strings_only_and_formula_characters_closed(reviewer):
    cells='<c r="A3"><v>NUMERIC_POISON</v></c><c r="B3" t="e"><v>ERROR_POISON</v></c>'\
        '<c r="C3" t="str"><f>FORMULA_POISON</f><v>001.20</v></c>'\
        '<c r="D3" t="s"><v>01</v></c><c r="E3" t="inlineStr"><is><t> 1e3 </t></is></c>'\
        '<c r="F3"><is><t>UNAUTHORIZED_INLINE</t></is></c>'
    projection=reviewer.project_workbooks(books(names_cells=cells));book=projection['books'][1]
    encoded=reviewer.canonical(book)
    for poison in (b'NUMERIC_POISON',b'ERROR_POISON',b'FORMULA_POISON',b'UNAUTHORIZED_INLINE',b'UNREFERENCED',b'CLOSED'):
        assert poison not in encoded
    assert all(sheet['selected'] for sheet in book['sheets'])
    values=book['sheets'][0]['rows'][1][1]
    assert values[0][1]==1 and values[0][4] is None and values[1][4] is None
    assert values[2][5]==[[{},None]] and values[2][7]=='001.20'
    assert values[3][4]=='01' and values[3][7]==' 001 &tail'
    assert values[4][7]==' 1e3 ' and values[5][6][3][0][2] is None


@pytest.mark.parametrize('cells',[
    '<c r="A3"><v>1</v><v>2</v></c>',
    '<c r="A3"><f>A1</f><f>A2</f></c>',
    '<c r="A3"><is/><is/></c>',
    '<c r="A3"/><c r="A03"/>',
    '<c r="B3"/><c r="A3"/>',
    '<c r="A3"/><c r="B4"/>',
    '<c r="XFE3"/>',
])
def test_all_selected_metadata_rejects_before_value_callbacks(reviewer,monkeypatch,cells):
    called=[];original=reviewer.worksheet_text
    monkeypatch.setattr(reviewer,'worksheet_text',lambda kind:called.append(kind) or original(kind))
    with pytest.raises(ValueError):reviewer.project_workbooks(books(master_cells=cells))
    assert called==[]


@pytest.mark.parametrize('value',['','+1',' 1','1 ','-1','2','9999999999999999999999999999999999'])
def test_shared_string_indices_are_not_coerced_or_silently_subsetted(reviewer,value):
    with pytest.raises(ValueError):reviewer.project_workbooks(books(names_cells='<c r="A3" t="s"><v>'+value+'</v></c>'))


def test_complete_projection_equality_never_accepts_subset(reviewer):
    payloads=books(master_cells='<c r="A3"><v>0</v></c>');expected=reviewer.project_workbooks(payloads)
    receipt=reviewer.audit(payloads,expected)
    assert receipt['passed'] and receipt['projection_sha256']==reviewer.sha(reviewer.canonical(expected))
    expected['books'][0]['sheets'][0]['rows'][1][1].clear()
    with pytest.raises(ValueError,match='COMPLETE_PROJECTION_EQUALITY'):reviewer.audit(payloads,expected)


def test_second_book_poison_precedes_every_xml_callback(reviewer,monkeypatch):
    payloads=books(master_cells='<c r="A3"><v>1</v></c>')
    poisoned=bytearray(payloads['Names.xlsx']);offset=poisoned.rfind(b'PK\1\2')
    poisoned[offset+16]^=1;payloads['Names.xlsx']=bytes(poisoned)
    calls=[];original=reviewer.xml_root
    def observed(*args,**kwargs):calls.append(True);return original(*args,**kwargs)
    monkeypatch.setattr(reviewer,'xml_root',observed)
    with pytest.raises(ValueError):reviewer.project_workbooks(payloads)
    assert calls==[]


def test_second_book_metadata_precedes_every_value_callback(reviewer,monkeypatch):
    payloads=books(master_cells='<c r="A3"><v>1</v></c>',names_cells='<c r="A3"><v/><v/></c>')
    calls=[];original=reviewer.worksheet_text
    monkeypatch.setattr(reviewer,'worksheet_text',lambda kind:calls.append(kind) or original(kind))
    with pytest.raises(ValueError):reviewer.project_workbooks(payloads)
    assert calls==[]


def test_fixed_xml_and_authorized_text_caps_reject_whole(reviewer):
    with pytest.raises(ValueError):reviewer.xml_root(b'<x>'+b'<y/>'*100000+b'</x>')
    body=('<worksheet xmlns="'+NS+'"><sheetData>'+''.join('<row r="'+str(i)+'"/>'
        for i in range(1,4098))+'</sheetData></worksheet>').encode()
    with pytest.raises(ValueError):reviewer.worksheet_metadata(reviewer.xml_root(body))
    with pytest.raises(ValueError):reviewer.project_workbooks(books(master_cells='<c r="A3"><v>'+('x'*16385)+'</v></c>'))


def test_full_projection_overflow_is_false_with_complete_digest(reviewer):
    # Legal decoded character budgets can still exceed the public ASCII envelope.
    cells=''.join('<c r="'+column+'3" t="str"><v>'+('\U0001d11e'*3000)+'</v></c>' for column in 'ABCDEF')
    payloads=books(master_cells=cells);expected=reviewer.project_workbooks(payloads)
    complete=(json.dumps(expected,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    assert len(complete)>393216
    receipt=reviewer.audit(payloads,expected)
    assert receipt['passed'] is False and receipt['failure']=='PROJECTION_CAP'
    assert receipt['whole_projection_compared'] is True
    assert receipt['projection_bytes']==len(complete) and receipt['projection_sha256']==reviewer.sha(complete)


def test_nested_and_foreign_rich_text_is_metadata_only(reviewer):
    cells='<c r="A3" t="inlineStr"><is><t>allowed</t><extLst><r><t>NESTED_SECRET</t></r></extLst>'\
        '<r xmlns="urn:foreign"><t>FOREIGN_SECRET</t></r></is></c>'
    projection=reviewer.project_workbooks(books(names_cells=cells))
    book=projection['books'][1];cell=book['sheets'][0]['rows'][1][1][0]
    assert cell[7]=='allowed'
    assert b'NESTED_SECRET' not in reviewer.canonical(book)
    assert b'FOREIGN_SECRET' not in reviewer.canonical(book)


def test_descriptor_streams_and_comment_signature_are_valid(reviewer):
    class Streaming(io.BytesIO):
        def seek(self,*_):raise OSError('manufactured nonseekable output')
    for streaming in (False,True):
        stream=Streaming() if streaming else io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('empty/',b'');archive.writestr('opaque',b'unchanged')
            archive.comment=b'comment contains a false PK\x05\x06 marker'
        assert reviewer.validated_parts(stream.getvalue())=={'empty/':b'','opaque':b'unchanged'}


def test_missing_cell_address_and_shared_value_are_not_invented(reviewer):
    payloads=books(master_cells='<c><v>7</v></c><c t="s"/><c t="str"><v/></c>')
    book=reviewer.project_workbooks(payloads)['books'][0];cells=book['sheets'][0]['rows'][1][1]
    assert cells[0][0]=={} and cells[0][4]=='7'
    assert cells[1][1]==0 and cells[1][7] is None
    assert cells[2][1]==1 and cells[2][7]==''
    assert book['shared_strings']==[]


def test_decoded_unicode_and_book_text_budget_are_exact(reviewer):
    # Budget belongs to one book across parts, not a freshly reset per-XML cap.
    budget=[1048575]
    body=('<sst xmlns="'+NS+'"><si><t>\u00e9</t></si></sst>').encode()
    with pytest.raises(ValueError,match='AUTHORIZED_BOOK_CHARACTER_CAP'):
        reviewer.xml_root(body,lambda stack,_:reviewer.main_text(stack),budget)
    body=('<sst xmlns="'+NS+'"><si><t>&#xE9;&amp;</t></si></sst>').encode()
    tree=reviewer.xml_root(body,lambda stack,_:reviewer.main_text(stack))
    assert reviewer.flatten_rich(tree)=='\u00e9&'


def replace_part(payload,name,transform):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return package([(item.filename,transform(archive.read(item)) if item.filename==name else archive.read(item))
            for item in archive.infolist()])


def test_only_selected_external_worksheet_is_rejected(reviewer):
    payloads=books()
    payloads['master_MCF10A.xlsx']=replace_part(payloads['master_MCF10A.xlsx'],'xl/_rels/workbook.xml.rels',
        lambda body:body.replace(b'Target="worksheets/sheet4.xml"',b'Target="https://closed.invalid/book" TargetMode="External"'))
    projection=reviewer.project_workbooks(payloads);closed=projection['books'][0]['sheets'][-1]
    assert closed['selected'] is False and closed['part'] is None and closed['rows'] is None
    assert closed['relationship']['TargetMode']=='External'
    payloads['Names.xlsx']=replace_part(payloads['Names.xlsx'],'xl/_rels/workbook.xml.rels',
        lambda body:body.replace(b'Target="worksheets/sheet2.xml"',b'Target="https://closed.invalid/book" TargetMode="External"'))
    with pytest.raises(ValueError,match='EXTERNAL_SHEET'):reviewer.project_workbooks(payloads)


def test_unreferenced_external_sst_stays_closed_but_reference_fails(reviewer):
    payloads=books()
    def external(body):
        return body.replace(b'Target="sharedStrings.xml"',b'Target="https://closed.invalid/strings" TargetMode="External"')
    payloads['Names.xlsx']=replace_part(payloads['Names.xlsx'],'xl/_rels/workbook.xml.rels',external)
    assert reviewer.project_workbooks(payloads)['books'][1]['shared_strings']==[]
    referenced=books(names_cells='<c r="A3" t="s"><v>1</v></c>')
    referenced['Names.xlsx']=replace_part(referenced['Names.xlsx'],'xl/_rels/workbook.xml.rels',external)
    with pytest.raises(ValueError):reviewer.project_workbooks(referenced)


def test_audit_compares_complete_stream_without_whole_body_copy(reviewer,monkeypatch):
    payloads=books(master_cells='<c r="A3"><v>7</v></c>');expected=reviewer.project_workbooks(payloads)
    complete=reviewer.canonical(expected);original=reviewer.canonical
    def no_whole_projection(value):
        if type(value) is dict and value.get('schema')=='bouhaddou2018_master_workbooks_projection_v1':
            raise AssertionError('whole projection encoding allocates another complete body')
        return original(value)
    monkeypatch.setattr(reviewer,'canonical',no_whole_projection)
    receipt=reviewer.audit(payloads,expected)
    assert receipt['passed'] and receipt['projection_bytes']==len(complete)
    assert receipt['projection_sha256']==reviewer.sha(complete)
