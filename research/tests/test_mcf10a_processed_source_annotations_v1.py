"""Manufactured B2 rows/XML only; never open accepted source members."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('annotations', ROOT/'scripts/inspect_mcf10a_processed_source_annotations_v1.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'


def rows(raw, delimiter=b',', columns=5, positions=(0, 2)):
    return list(worker.iter_identifier_rows(io.BytesIO(raw), delimiter, columns, positions))


def test_unselected_outcome_bytes_are_never_decoded_or_converted(monkeypatch):
    seen = []; original = worker.decode_identifier
    def decode(value, row, column):
        seen.append(value); return original(value, row, column)
    monkeypatch.setattr(worker, 'decode_identifier', decode)
    actual = rows(b'P12345-2,\xffNaN,GENE,1e999,\xfe\r\nGROUP;P2,0,A;B,inf,garbage\n')
    assert actual == [{'row': 1, 'values': ['P12345-2', 'GENE']}, {'row': 2, 'values': ['GROUP;P2', 'A;B']}]
    assert seen == [b'P12345-2', b'GENE', b'GROUP;P2', b'A;B']


def test_quotes_multiline_CRLF_blanks_groups_and_suffixes_are_lossless():
    actual = rows(b'"P,1-2",0,"A\r\nB",0,0\r\n,0,,0,0\nA"B,0,"C""D",0,0')
    assert actual == [{'row': 1, 'values': ['P,1-2', 'A\r\nB']},
        {'row': 2, 'values': ['', '']}, {'row': 3, 'values': ['A"B', 'C"D']}]
    assert list(worker.iter_identifier_rows(io.BytesIO(b'\nP,0,G,0,0\n'), b',', 5, (0, 2), initial_skip_LF=True))[0]['row'] == 1


@pytest.mark.parametrize('raw,code', [(b'P,0,G,0\n','ROW_FIELD_COUNT'),
    (b'P,0,G,0,0,0\n','ROW_FIELD_COUNT'), (b'"P"x,0,G,0,0\n','ROW_QUOTES'),
    (b'P,0,"G\n','ROW_QUOTES'), (b'\xff,0,G,0,0\n','IDENTIFIER_UTF8'),
    (b'P,0,G\x00,0,0\n','IDENTIFIER_CONTROL'), (b'\n','ROW_FIELD_COUNT')])
def test_malformed_rows_fail_without_source_text(raw, code):
    with pytest.raises(worker.InspectionError) as caught: rows(raw)
    assert caught.value.code == code and 'P,' not in str(caught.value)


def test_all_records_are_retained_before_exact_descriptive_gene_census(tmp_path):
    path = tmp_path/'ids.jsonl'
    values = [{'row': 1, 'values': ['P1', 'GENE']}, {'row': 2, 'values': ['P2', 'GENE;OTHER']},
        {'row': 3, 'values': ['P3-2', 'GENE ']}, {'row': 4, 'values': ['', '']},
        {'row': 5, 'values': ['P1', 'GENE']}]
    path.write_bytes(b''.join(worker.encoded(row) for row in values))
    census = worker.gene_census(path, 1, ['GENE', 'OTHER'])
    assert census == {'rows': 5, 'blank_gene_rows': 1, 'unmatched_or_grouped_gene_rows': 2,
        'exact_gene_rows': {'GENE': 2, 'OTHER': 0}}
    assert [json.loads(line) for line in path.read_text().splitlines()] == values


def test_row_count_record_and_selected_field_caps_are_real(monkeypatch):
    monkeypatch.setattr(worker, 'MAX_ROWS', 1)
    with pytest.raises(worker.InspectionError, match='ROW_COUNT'): rows(b'P,0,G,0,0\nP,0,G,0,0\n')
    monkeypatch.setattr(worker, 'MAX_SELECTED_FIELD', 2)
    with pytest.raises(worker.InspectionError, match='IDENTIFIER_BYTES'): rows(b'LONG,0,G,0,0\n')
    monkeypatch.setattr(worker, 'MAX_RECORD', 10)
    with pytest.raises(worker.InspectionError, match='ROW_BYTES'): rows(b'P,0123456789,G,0,0\n')


def test_methods_only_body_paragraphs_no_tables_fields_or_objects():
    xml = f'''<w:document xmlns:w="{W}"><w:body>
    <w:p><w:r><w:t>Protocol 12 h</w:t><w:tab/><w:t>retained</w:t></w:r>
      <w:fldSimple w:instr="POISON"><w:r><w:t>POISON field</w:t></w:r></w:fldSimple>
      <w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText>POISON</w:instrText></w:r>
      <w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>POISON result</w:t></w:r>
      <w:r><w:fldChar w:fldCharType="end"/></w:r>
      <w:r><w:drawing><w:t>POISON image</w:t></w:drawing></w:r></w:p>
    <w:tbl><w:tr><w:tc><w:p><w:r><w:t>POISON outcome</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
    <w:p><w:r><w:t>License wording unverified</w:t><w:br/><w:t>next</w:t></w:r></w:p>
    </w:body></w:document>'''.encode()
    paragraphs = []; report = worker.extract_methods(io.BytesIO(xml), paragraphs.append)
    assert paragraphs == [{'paragraph': 1, 'text': 'Protocol 12 h\tretained'},
        {'paragraph': 2, 'text': 'License wording unverified\nnext'}]
    assert report['paragraphs'] == 2 and report['table_subtrees_skipped'] == 1
    assert report['XML_bytes'] == len(xml) and report['XML_sha256'] == hashlib.sha256(xml).hexdigest()
    assert 'POISON' not in str(paragraphs)


@pytest.mark.parametrize('encoding', ['utf-8','utf-16'])
def test_methods_DTD_entities_reject_without_fetch_or_value_leak(encoding):
    xml = f'<?xml version="1.0" encoding="{encoding}"?><!DOCTYPE x [<!ENTITY poison "POISON">]><w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>&poison;</w:t></w:r></w:p></w:body></w:document>'
    output = []
    with pytest.raises(worker.InspectionError, match='XML_DTD_ENTITY'): worker.extract_methods(io.BytesIO(xml.encode(encoding)), output.append)
    assert not output


def test_methods_xml_prefixes_and_caps_preserve_completed_paragraphs(monkeypatch):
    xml = f'<w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>first</w:t></w:r></w:p>'.encode()
    paragraphs = []
    with pytest.raises(worker.InspectionError, match='XML_FORMAT'): worker.extract_methods(io.BytesIO(xml), paragraphs.append)
    assert paragraphs == [{'paragraph': 1, 'text': 'first'}]
    monkeypatch.setattr(worker, 'MAX_XML', 8)
    with pytest.raises(worker.InspectionError, match='XML_BYTES'): worker.extract_methods(io.BytesIO(xml), lambda _: None)


def test_lazy_profile_declares_only_fixed_identifier_positions(monkeypatch):
    monkeypatch.setattr(worker, 'contracts', lambda: pytest.fail('Actual contracts activated'))
    profile = worker.profile_contract()
    assert profile['table_positions'] == {'Table3': [0,1,3,4,8], 'Table4': [0,1,2]}
    assert profile['private_journal']['maximum_bytes'] == 4194304 and profile['limits']['CPU_seconds'] == 120
    plan = {**profile, 'status':'DRAFT', 'metadata_contract_sha256':'a'*64,
        'input_sha256':dict.fromkeys(worker.INPUTS,'b'*64), 'phase_files':list(worker.PHASE_FILES), 'approval_sha256':{}}
    worker.require_plan(plan,frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)


def test_journal_append_uses_allocation_guard_without_rehashing_prefixes(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'derived')
    journal=worker.DerivedJournal()
    monkeypatch.setattr(worker,'digest',lambda _:pytest.fail('Per-row prefix rehash'))
    try: journal.append('table3_identifiers.jsonl',{'row':1,'values':['P','G']})
    finally: journal.close()


def test_invalid_later_row_preserves_completed_private_prefix_and_false_inventory(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'derived')
    journal=worker.DerivedJournal(); failure=None
    try:
        for record in worker.iter_identifier_rows(io.BytesIO(b'P,0,G,0,0\nBROKEN\n'),b',',5,(0,2)):
            journal.append('table3_identifiers.jsonl',record)
    except worker.InspectionError as error: failure=worker.error_record(error)
    snapshot=journal.finish({'input_sha256':{}},'a'*64,'b'*64,
        {'completed_tables':[],'Methods_completed':False},failure)
    assert set(snapshot['files'])=={*worker.DATA_FILES,'inventory.json'}
    retained=(worker.PRIVATE/'table3_identifiers.jsonl').read_bytes()
    assert json.loads(retained)=={'row':1,'values':['P','G']}
    assert json.loads((worker.PRIVATE/'inventory.json').read_bytes())['failure']=={
        'type':'InspectionError','code':'ROW_FIELD_COUNT','row':2,'column':0}


def test_cache_exhaustion_fails_before_writing_or_truncating_a_record(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'derived');journal=worker.DerivedJournal()
    try:
        with pytest.raises(worker.InspectionError,match='DERIVED_CACHE_RESERVE'):
            journal.append(worker.DATA_FILES[0],{'row':1,'values':['X'*4194304]})
        assert (worker.PRIVATE/worker.DATA_FILES[0]).stat().st_size==0
    finally: journal.close()


def manufactured_sources(tmp_path):
    """Fresh fake opaque archives; reuse immutable format helpers on fake bytes."""
    import gzip,tarfile,types,zipfile
    old_spec=importlib.util.spec_from_file_location('B1_pure_fixture',ROOT/worker.B1_WORKER)
    B1=importlib.util.module_from_spec(old_spec);old_spec.loader.exec_module(B1)
    source_spec=importlib.util.spec_from_file_location('A_pure_fixture',ROOT/B1.SOURCE_WORKER)
    tools=importlib.util.module_from_spec(source_spec);source_spec.loader.exec_module(tools)
    source=tmp_path/'opaque';source.mkdir()
    old=types.SimpleNamespace(PRIVATE=source,MemberStream=B1.MemberStream,read_first_record=B1.read_first_record,
        inspect_docx_index=B1.inspect_docx_index,load_source_tools=lambda:tools,read=worker.read)
    package=io.BytesIO()
    xml=f'<w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>Protocol 12 h</w:t></w:r></w:p></w:body></w:document>'.encode()
    with zipfile.ZipFile(package,'w') as archive:
        archive.writestr('[Content_Types].xml',b'opaque');archive.writestr('_rels/.rels',b'opaque')
        archive.writestr('word/document.xml',xml)
    payloads=[b'A,B,C,D,E,F,G,H,I,J,K\r\nEXP,P1,\xff,P1-2,GENE,NaN,inf,x,PUB,x,x\r\n',
        b'\t'.join([b'Protein',b'Gene',b'Description']+[b'block']*28)+b'\n'+
        b'\t'.join([b'P2',b'GENE;OTHER',b'description']+[b'\xffPOISON']*28)+b'\n',package.getvalue()]
    targets=[];entries=[]
    for i,payload in enumerate(payloads):
        archive_name=f'fixture{i}.tgz';member_name=f'fixture{i}.bin'
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w',format=tarfile.USTAR_FORMAT) as archive:
            info=tarfile.TarInfo(member_name);info.size=len(payload);archive.addfile(info,io.BytesIO(payload))
        path=source/archive_name;path.write_bytes(gzip.compress(buffer.getvalue(),mtime=0))
        validation=tools.inspect_tgz(path);entries.append({'name':archive_name,'validation':validation})
        target={'archive':archive_name,'member_name':member_name,'member_bytes':len(payload),
            'member_sha256':hashlib.sha256(payload).hexdigest(),'output':worker.DATA_FILES[i]}
        if i<2:
            target.update(name=f'Table{i+3}',header=B1.read_first_record(io.BytesIO(payload)),
                positions=[0,1,3,4,8] if i==0 else [0,1,2],gene_value_position=3 if i==0 else 1)
        else:
            index=B1.inspect_docx_index(payload)
            target.update(DOCX_index=index,XML_entry=next(row for row in index['selected_entries'] if row[0]=='word/document.xml'))
        targets.append(target)
    (source/'inventory.json').write_bytes(worker.encoded({'failure':None,'extraction_or_member_interpretation':False,'archives':entries}))
    return old,{'tables':targets[:2],'Methods':targets[2],'reference_genes':['GENE','OTHER']}


def test_complete_synthetic_intake_retains_all_IDs_before_census_and_one_XML_only(tmp_path,monkeypatch):
    import zipfile
    old,metadata=manufactured_sources(tmp_path)
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'derived');journal=worker.DerivedJournal()
    opened=[];original=zipfile.ZipFile.open
    def only_XML(archive,name,*args,**kwargs):
        opened.append(name.filename if isinstance(name,zipfile.ZipInfo) else name)
        assert opened[-1]=='word/document.xml'
        return original(archive,name,*args,**kwargs)
    monkeypatch.setattr(zipfile.ZipFile,'open',only_XML)
    progress={'completed_tables':[],'identifier_rows':{},'Methods_completed':False}
    worker.inspect_sources(metadata,old,journal,progress)
    assert progress['completed_tables']==['Table3','Table4'] and progress['identifier_rows']=={'Table3':1,'Table4':1}
    assert progress['gene_census']['Table3']['exact_gene_rows']['GENE']==1
    assert progress['gene_census']['Table4']['unmatched_or_grouped_gene_rows']==1
    assert opened==['word/document.xml'] and progress['Methods']['selected_XML_CRC_verified'] is True
    for name in worker.DATA_FILES: assert b'POISON' not in (worker.PRIVATE/name).read_bytes()


def test_public_pin_tamper_rejects_before_any_derived_or_source_intake(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    pin=tmp_path/'pin.txt';pin.write_bytes(b'original');checksum=worker.digest(pin)
    plan={'input_sha256':{'pin.txt':checksum}}
    path=tmp_path/'plan.json';path.write_bytes(worker.encoded(plan));expected=worker.digest(path)
    monkeypatch.setattr(worker,'FIXED_PINS',{'pin.txt':checksum})
    monkeypatch.setattr(worker,'require_plan',lambda *a,**k:None)
    monkeypatch.setattr(worker,'source_evidence',lambda:pytest.fail('Unauthenticated source evidence read'))
    monkeypatch.setattr(worker,'DerivedJournal',lambda:pytest.fail('Derived outputs created'))
    pin.write_bytes(b'changed')
    with pytest.raises(worker.InspectionError,match='PUBLIC_PIN_CHANGED'):worker.run(path,expected)


def test_frozen_header_change_rejects_before_any_identifier_decode(tmp_path,monkeypatch):
    old,metadata=manufactured_sources(tmp_path)
    metadata['tables'][0]['header']['record_sha256']='a'*64
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'derived');journal=worker.DerivedJournal()
    monkeypatch.setattr(worker,'decode_identifier',lambda *a:pytest.fail('Changed header allowed ID decoding'))
    try:
        with pytest.raises(worker.InspectionError,match='FROZEN_TABLE_HEADER'):
            worker.inspect_sources(metadata,old,journal,{'completed_tables':[],'identifier_rows':{},'Methods_completed':False})
        assert all((worker.PRIVATE/name).stat().st_size==0 for name in worker.DATA_FILES)
    finally:journal.close()


def test_late_resource_failure_retains_false_public_and_private_receipts(tmp_path,monkeypatch):
    import types
    (tmp_path/'results').mkdir();monkeypatch.setattr(worker,'ROOT',tmp_path)
    monkeypatch.setattr(worker,'PRIVATE',tmp_path/'derived')
    plan={'phase_files':[worker.RESULT],'input_sha256':{},'approval_sha256':{},'metadata_contract_sha256':'a'*64}
    path=tmp_path/'plan.json';path.write_bytes(worker.encoded(plan))
    for name in ('require_plan','authenticate','verify_approvals'):monkeypatch.setattr(worker,name,lambda *a,**k:None)
    monkeypatch.setattr(worker.os,'sched_setaffinity',lambda *a:None,raising=False)
    monkeypatch.setattr(worker.resource,'setrlimit',lambda *a:None)
    snapshot={'files':{'inventory.json':{'sha256':'b'*64}}};seen=[]
    old=types.SimpleNamespace(private_inventory=lambda _:seen.append('source_hash') or snapshot)
    metadata={'source_private_inventory':{},'source_inventory_file_sha256':'b'*64,'reference_gene_order_sha256':'c'*64}
    monkeypatch.setattr(worker,'contracts',lambda:metadata)
    monkeypatch.setattr(worker,'contract_digest',lambda _:'a'*64)
    monkeypatch.setattr(worker,'load_B1',lambda:old)
    def complete(metadata,old,journal,progress):
        journal.append(worker.DATA_FILES[0],{'row':1,'values':['P','G']})
        progress.update(completed_tables=['Table3','Table4'],Methods_completed=True)
    monkeypatch.setattr(worker,'inspect_sources',complete)
    def floor(plan,extra=0,prelaunch=False):
        if extra:raise worker.InspectionError('RESOURCE_LIMIT')
        return {}
    monkeypatch.setattr(worker,'resources',floor)
    assert worker.run(path,worker.digest(path))==1
    report=json.loads((tmp_path/worker.RESULT).read_bytes())
    private=json.loads((worker.PRIVATE/'inventory.json').read_bytes())
    assert report['passed'] is False and report['failure']['code']==private['failure']['code']=='RESOURCE_LIMIT'
    assert report['all4_source_private_files_unchanged_before_after'] is True and len(seen)==2
    assert report['private_journal']['files'][worker.DATA_FILES[0]]['bytes']>0
    assert report['numeric_outcome_cells_decoded']==report['fit_block_ID_cells_decoded']==0
