"""RAM-only manufactured workbook scope and preservation tests."""
import copy
import importlib.util
import io
from pathlib import Path
import struct
import zipfile

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('master_workbooks',ROOT/'scripts/inspect_bouhaddou2018_master_workbooks_v1.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
S='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P='http://schemas.openxmlformats.org/package/2006/relationships'


def workbook(sheets,*,shared=None,styles=None):
    payload=io.BytesIO();nodes=[];relationships=[]
    with zipfile.ZipFile(payload,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for index,(name,body) in enumerate(sheets,1):
            nodes.append(f'<sheet name="{name}" sheetId="{index}" r:id="r{index}"/>')
            relationships.append(f'<Relationship Id="r{index}" Type="{R}/worksheet" Target="worksheets/sheet{index}.xml"/>')
            archive.writestr(f'xl/worksheets/sheet{index}.xml',f'<worksheet xmlns="{S}">{body}</worksheet>')
        if shared is not None:
            relationships.append(f'<Relationship Id="sst" Type="{R}/sharedStrings" Target="sharedStrings.xml"/>')
            archive.writestr('xl/sharedStrings.xml',f'<sst xmlns="{S}">{shared}</sst>')
        if styles is not None:
            relationships.append(f'<Relationship Id="styles" Type="{R}/styles" Target="styles.xml"/>')
            archive.writestr('xl/styles.xml',f'<styleSheet xmlns="{S}">{styles}</styleSheet>')
        archive.writestr('xl/workbook.xml',f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets>{"".join(nodes)}</sheets><calcPr calcId="1"/></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="{P}">{"".join(relationships)}</Relationships>')
    return payload.getvalue()


def books():
    rich='<si><r><t xml:space="preserve"> DUSP6 </t></r><rPh sb="0" eb="1"><t>PHONETIC_SECRET</t></rPh></si><si><t>UNREFERENCED_SECRET</t></si>'
    master=workbook([('gene','<dimension ref="A1:D2"/><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>1</v></c><c r="C1"><f t="shared" si="2" ref="C1:C2">ROUND(B1,0)</f><v>2</v></c><c r="D1" t="e"><v>#DIV/0!</v></c></row><row r="2" hidden="1"><c r="C2"><f t="shared" si="2"/><v/></c></row></sheetData>'),
        ('cellparams','<sheetData><row><c t="inlineStr"><is><t>volume</t></is></c></row></sheetData>'),
        ('tlparams','<sheetData><row r="1"><c r="A1" t="n" s="0"><v>1e-3</v></c></row></sheetData>'),
        ('unselected','<sheetData><row r="1"><c r="A1"><v>OTHER_SHEET_SECRET</v></c></row></sheetData>')],shared=rich,
        styles='<numFmts count="1"><numFmt numFmtId="164" formatCode="0.00"/></numFmts>')
    names=workbook([('labels','<cols><col min="1" max="2" hidden="1"/></cols><sheetData><row r="1"><c r="A1" t="n"><v>NUMERIC_SECRET</v></c><c r="B1" t="str"><v>DUSP6</v></c><c r="C1" t="inlineStr"><is><r><t>MKP3</t></r><extLst><t>NESTED_SECRET</t></extLst><x:r xmlns:x="urn:foreign"><x:t>FOREIGN_SECRET</x:t></x:r><x:c xmlns:x="urn:foreign" t="str"><x:v>PSEUDOCELL_SECRET</x:v></x:c></is></c><c r="D1" t="str"><f>FORMULA_SECRET</f><v>derived</v></c><c r="E1" t="s"><v>0</v></c></row></sheetData><mergeCells count="1"><mergeCell ref="B2:C2"/></mergeCells>')],shared=rich)
    return {'master_MCF10A.xlsx':master,'Names.xlsx':names}


def test_complete_projection_preserves_master_tokens_and_names_character_barrier():
    observed=[];result=worker.project_books(books(),character_observer=lambda text:observed.append(text))
    master,names=result['books'];gene=master['sheets'][0];cells=gene['rows'][0][1]
    assert cells[0][-1]==' DUSP6 ' and cells[1][4]=='1' and cells[2][5][0][1]=='ROUND(B1,0)'
    assert cells[3][4]=='#DIV/0!' and gene['rows'][1][1][0][4]==''
    assert gene['rows'][1][1][0][5]==[[{'t':'shared','si':'2'},'']]
    assert master['sheets'][3]['selected'] is False and master['sheets'][3]['rows'] is None
    name_cells=names['sheets'][0]['rows'][0][1]
    assert name_cells[0][1]==1 and name_cells[0][4] is None
    assert name_cells[1][-1]=='DUSP6' and name_cells[2][-1]=='MKP3'
    assert name_cells[3][5]==[[{},None]] and name_cells[3][-1]=='derived'
    joined=''.join(observed)
    for forbidden in ('NUMERIC_SECRET','FORMULA_SECRET','OTHER_SHEET_SECRET','UNREFERENCED_SECRET','PHONETIC_SECRET','NESTED_SECRET','FOREIGN_SECRET','PSEUDOCELL_SECRET'):
        assert forbidden not in joined and forbidden not in worker.encoded(result).decode()
    assert result['representation']=='XML-decoded character data; not original byte lexemes'


def test_all_metadata_guards_precede_any_authorized_character_callback():
    payloads=books();original=payloads['Names.xlsx'];out=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(original)) as archive,zipfile.ZipFile(out,'w') as changed:
        for row in archive.infolist():
            data=archive.read(row)
            if row.filename=='xl/worksheets/sheet1.xml':data=data.replace(b'<v>DUSP6</v>',b'<v>DUSP6</v><v>duplicate</v>')
            changed.writestr(row.filename,data)
    payloads['Names.xlsx']=out.getvalue();observed=[]
    with pytest.raises(ValueError):worker.project_books(payloads,character_observer=observed.append)
    assert observed==[]


def test_XML_depth_bound_counts_the_new_element_before_accepting_it():
    assert worker.xml_tree(b'<x>'*64+b'</x>'*64)[0]=='x'
    with pytest.raises(ValueError,match='XML_NODE_DEPTH_CAP'):
        worker.xml_tree(b'<x>'*65+b'</x>'*65)


@pytest.mark.parametrize('method',(zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED))
def test_all_compressed_member_bytes_are_verified_before_either_book_XML(method,monkeypatch):
    payloads=books();stream=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payloads['Names.xlsx'])) as original,zipfile.ZipFile(stream,'w',compression=method) as changed:
        for entry in original.infolist():changed.writestr(entry.filename,original.read(entry))
    original=stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        entry=archive.infolist()[-1];directory=archive.start_dir
    header=struct.unpack_from('<4s5H3I2H',original,entry.header_offset)
    stop=entry.header_offset+30+header[9]+header[10]+entry.compress_size
    changed=bytearray(original[:stop]+b'JUNK'+original[stop:])
    central=original.rfind(b'PK\x01\x02')+4;end=original.rfind(b'PK\x05\x06')+4
    struct.pack_into('<I',changed,entry.header_offset+18,entry.compress_size+4)
    struct.pack_into('<I',changed,central+20,entry.compress_size+4)
    struct.pack_into('<I',changed,end+16,directory+4)
    payloads['Names.xlsx']=bytes(changed);calls=[];parse=worker.xml_tree
    def spy(*args,**kwargs):calls.append(True);return parse(*args,**kwargs)
    monkeypatch.setattr(worker,'xml_tree',spy)
    with pytest.raises(ValueError,match='OPAQUE_COMPRESSED_BOUNDARY'):worker.project_books(payloads)
    assert calls==[]


def test_missing_required_sheet_and_duplicate_addresses_fail_whole_projection():
    payloads=books();payloads['master_MCF10A.xlsx']=workbook([('gene','<sheetData/>')])
    with pytest.raises(ValueError):worker.project_books(payloads)
    payloads=books();payloads['Names.xlsx']=workbook([('names','<sheetData><row r="1"><c r="A1"/><c r="A1"/></row></sheetData>')])
    with pytest.raises(ValueError):worker.project_books(payloads)


def test_absent_type_style_missing_cache_and_empty_text_are_distinct():
    payloads=books();payloads['Names.xlsx']=workbook([('names','<sheetData><row><c><v>numeric_closed</v></c><c t="str"><v/></c><c t="str" s="0"/><c t="inlineStr"><is><t/></is></c></row></sheetData>')])
    cells=worker.project_books(payloads)['books'][1]['sheets'][0]['rows'][0][1]
    assert cells[0][0]=={} and cells[0][1]==1 and cells[0][4] is None
    assert cells[1][-1]=='' and cells[2][-1] is None and cells[2][0]['s']=='0'
    assert cells[3][-1]==''


def test_full_census_forecast_before_any_real_workbook_body():
    gene='<sheetData>'+''.join('<row r="%d">'%r+''.join('<c r="%s%d"><v>1.2345678901234567e-10</v></c>'%(chr(65+c),r) for c in range(18))+'</row>' for r in range(1,142))+'</sheetData>'
    labels='<sheetData>'+''.join(f'<row r="{r}"><c r="A{r}" t="str"><v>GENE_{r}</v></c><c r="B{r}"><v>closed</v></c></row>' for r in range(1,774))+'</sheetData>'
    payloads={'master_MCF10A.xlsx':workbook([('gene',gene),('cellparams','<sheetData/>'),('tlparams','<sheetData/>')]),
        'Names.xlsx':workbook([('names',labels)])}
    result=worker.project_books(payloads)
    assert result['books'][0]['sheets'][0]['counts']['cells']==141*18
    assert result['books'][1]['sheets'][0]['counts']['string_cells']==773
    assert len(worker.encoded(result))<393216


def test_overflow_keeps_earlier_failure_and_drops_entire_projection():
    report={'schema':'test','passed':False,'failure':{'code':'EARLIER'},'projection':{'large':'x'*400000}}
    result=worker.strict_json(worker.bounded_result(report))
    assert result['passed'] is False and result['projection'] is None
    assert result['pre_publication_failure']==report['failure'] and result['candidate_bytes']>393216


def test_repeated_shared_label_is_cached_and_whole_result_overflow_is_streamed(monkeypatch):
    payloads=books();label='X'*4096
    cells=[f'<c r="A{r}" t="s"><v>0</v></c>' for r in range(1,257)]
    rows=''.join(f'<row r="{r}">{cell}</row>' for r,cell in enumerate(cells,1))
    rich='<si><r><t>'+label[:2048]+'</t></r><r><t>'+label[2048:]+'</t></r></si>'
    payloads['Names.xlsx']=workbook([('names','<sheetData>'+rows+'</sheetData>')],shared=rich)
    projection=worker.project_books(payloads);values=[row[1][0][-1] for row in projection['books'][1]['sheets'][0]['rows']]
    assert all(value is values[0] for value in values)
    report={'schema':'test','passed':False,'failure':{'code':'EARLIER'},'projection':projection}
    expected=worker.encoded(report);original=worker.encoded
    def guarded(value):
        if value is report or value is projection:raise AssertionError('whole candidate encoding allocated')
        return original(value)
    monkeypatch.setattr(worker,'encoded',guarded)
    result=worker.strict_json(worker.bounded_result(report))
    assert result['candidate_bytes']==len(expected) and result['candidate_sha256']==worker.sha(expected)
    assert result['projection'] is None and result['pre_publication_failure']==report['failure']


def rewrite(payload,part,replace):
    output=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive,zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as changed:
        for row in archive.infolist():
            body=archive.read(row)
            changed.writestr(row.filename,replace(body) if row.filename==part else body)
    return output.getvalue()


def test_unreferenced_external_SST_stays_closed_but_referenced_external_fails():
    payloads=books();payloads['Names.xlsx']=workbook([('names','<sheetData><row><c t="str"><v>literal</v></c></row></sheetData>')],shared='<si><t>closed</t></si>')
    external=lambda data:data.replace(b'Target="sharedStrings.xml"',b'Target="https://invalid.example/closed" TargetMode="External"')
    payloads['Names.xlsx']=rewrite(payloads['Names.xlsx'],'xl/_rels/workbook.xml.rels',external)
    assert worker.project_books(payloads)['books'][1]['shared_strings']==[]
    payloads['Names.xlsx']=rewrite(payloads['Names.xlsx'],'xl/worksheets/sheet1.xml',lambda body:body.replace(b't="str"',b't="s"').replace(b'literal',b'0'))
    with pytest.raises(ValueError):worker.project_books(payloads)


def test_bounded_ZIP_comment_is_opaque_and_never_trailing_unindexed_data():
    payloads=books();buffer=io.BytesIO(payloads['Names.xlsx'])
    with zipfile.ZipFile(buffer,'a') as archive:archive.comment=b'opaque PK\x05\x06 not an end record'
    payloads['Names.xlsx']=buffer.getvalue()
    assert worker.project_books(payloads)['books'][1]['name']=='Names.xlsx'
    with pytest.raises(ValueError):worker.opaque_package(payloads['Names.xlsx']+b'trailing bytes')


def fake_main(monkeypatch,case='success'):
    payloads=books();snapshot=copy.deepcopy(payloads);memory={};modes={};directory=False
    plan={'metadata_contract_sha256':'a'*64,'input_sha256':{worker.AUDITOR:'b'*64},'approval_sha256':{}}
    class FakePath:
        def __init__(self,name):self.name=name
        def __eq__(self,other):return isinstance(other,FakePath) and self.name==other.name
        @property
        def parent(self):return FakePath(self.name.rsplit('/',1)[0])
        def resolve(self):return self
        def exists(self):return directory if self.name==worker.OUTPUT_DIR else self.name in memory
        def is_symlink(self):return False
        def mkdir(self,mode):
            nonlocal directory
            assert mode==0o700;directory=True
    class FakeRoot:
        def __truediv__(self,name):return FakePath(name)
    def identity(name):
        if name in memory:return {'bytes':len(memory[name]),'sha256':worker.sha(memory[name]),'mode':modes[name]}
        return {'bytes':1,'sha256':'f'*64 if name==worker.FINAL else 'c'*64,'mode':0o600}
    def acquire():
        if case=='getter_raises':raise TimeoutError('getter pending after attempt')
        return {'failure':None,'HTTP_calls':1,'eof':True,'received_bytes':worker.ARCHIVE_BYTES,
            'raw_sha256':worker.ARCHIVE_SHA},b'synthetic archive'
    outer={'passed':True,'whole_bytes':worker.ARCHIVE_BYTES,'decoded_members':2,'selected':{}}
    def audit(selected,projection):
        assert selected==snapshot
        return {'schema':worker.PHASE+'_xml_audit','passed':True,'whole_projection_compared':True,
            'projection_sha256':worker.sha(worker.encoded(projection)),'projection_bytes':len(worker.encoded(projection)),
            'books':{name:{'bytes':len(body),'sha256':worker.sha(body)} for name,body in selected.items()}}
    def helpers(name,checksum,names):
        if name==worker.CAPTURE_HELPER:return {'acquire':acquire,'select_members':lambda *args:{worker.BASE+k:v for k,v in payloads.items()}}
        if name==worker.MANUAL_HELPER:return {'_audit_bound':lambda *args:outer}
        assert name==worker.AUDITOR;return {'audit':audit}
    def write(name,body,cap,mode=0o600,guard=True):
        assert name not in memory and len(body)<=cap
        if case=='short_write' and name==worker.RAW_FILES[0]:
            memory[name]=body[:3];modes[name]=mode;raise OSError('manufactured short write')
        memory[name]=body;modes[name]=mode
        if case=='changed_book' and name==worker.SAVED_REVIEW:memory[worker.RAW_FILES[0]]+=b'changed'
    def raw():
        assert directory
        return {name:({'present':True,**identity(name)} if name in memory else {'present':False}) for name in worker.RAW_FILES}
    import resource
    monkeypatch.setattr(resource,'setrlimit',lambda *args:None);monkeypatch.setattr(worker,'ROOT',FakeRoot())
    monkeypatch.setattr(worker,'identity',identity);monkeypatch.setattr(worker,'read',lambda name:plan)
    monkeypatch.setattr(worker,'verify_approvals',lambda *args:True);monkeypatch.setattr(worker,'authenticate',lambda *args:{'entries':[]})
    monkeypatch.setattr(worker,'resources',lambda *args,**kwargs:{});monkeypatch.setattr(worker,'held',helpers)
    monkeypatch.setattr(worker,'write_new',write);monkeypatch.setattr(worker,'raw_inventory',raw)
    return memory,snapshot,payloads


def test_RAM_main_publication_binds_both_books_projection_and_two_audits(monkeypatch):
    memory,snapshot,payloads=fake_main(monkeypatch)
    assert worker.main('f'*64,'e'*64) is True
    result=worker.strict_json(memory[worker.RESULT]);audit=worker.strict_json(memory[worker.SAVED_REVIEW])
    assert result['passed'] is audit['passed'] is True and result['selected_files_unchanged_after']
    assert result['projection_sha256']==audit['audit']['projection_sha256']
    assert result['independent_audit_sha256']==worker.sha(memory[worker.SAVED_REVIEW])
    assert len(result['selected'])==2 and all(row['mode']==0o400 for row in result['selected'].values())
    assert payloads==snapshot


def test_RAM_main_getter_unknown_count_and_partial_raw_write_are_preserved(monkeypatch):
    for case in ('getter_raises','short_write'):
        with monkeypatch.context() as patch:
            memory,_,_=fake_main(patch,case)
            assert worker.main('f'*64,'e'*64) is False
            result=worker.strict_json(memory[worker.RESULT])
            assert result['passed'] is False and result['failure'] and result['selected']=={}
            if case=='getter_raises':assert result['HTTP_calls'] is None and result['capture'] is None
            else:assert result['raw_artifacts'][worker.RAW_FILES[0]]['bytes']==3 and len(memory[worker.RAW_FILES[0]])==3


def test_completed_book_change_before_postbaseline_never_claims_preservation(monkeypatch):
    memory,_,_=fake_main(monkeypatch,'changed_book')
    assert worker.main('f'*64,'e'*64) is False
    result=worker.strict_json(memory[worker.RESULT])
    assert result['selected_files_unchanged_after'] is False and result['preservation_checks']['raw'] is False


def test_contract_and_fake_frozen_graph_are_acyclic_and_inputs_closed(monkeypatch):
    draft={'schema':worker.PHASE+'_plan','phase':worker.PHASE,'status':'DRAFT','contract':worker.contracts(),
        'metadata_contract_sha256':worker.sha(worker.encoded(worker.contracts())),
        'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},'approval_sha256':{}}
    assert worker.require_plan(draft,False) and 2*len(worker.encoded(draft))+4416<=24576
    assert len(worker.PHASE_FILES)==len(set(worker.PHASE_FILES))==18 and sum(worker.PARTITION.values())==786432
    broken={**draft,'status':'FROZEN','approval_sha256':{worker.PEER_REVIEW:'b'*64,worker.ROOT_REVIEW:'c'*64,'../private':'d'*64}}
    with pytest.raises(ValueError):worker.require_plan(broken,True)
