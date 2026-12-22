"""Synthetic directory metadata only; no member is opened by the auditor."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import struct
import zipfile

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def auditor():
    spec=importlib.util.spec_from_file_location('manual_corrected_directory',
        ROOT/'code_history/review_bouhaddou2018_corrected_code_directory_v2.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


@pytest.fixture
def producer():
    spec=importlib.util.spec_from_file_location('synthetic_corrected_directory_source',
        ROOT/'scripts/inspect_bouhaddou2018_corrected_code_directory_v2.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def archive(names=('one.m','folder/','folder/\u03bc.m'),*,comment=b'outer\x00comment',extra=b'\xfe\xca\x02\x00ab'):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',allowZip64=False) as stream:
        stream.comment=comment
        for position,name in enumerate(names):
            entry=zipfile.ZipInfo(name,(2020,2,3,4,5,6));entry.create_system=3
            entry.internal_attr=position;entry.external_attr=(0o40700 if name.endswith('/') else 0o100600)<<16
            entry.extra=extra;entry.comment=b'entry\x00'+bytes([position%256]);entry.compress_type=zipfile.ZIP_DEFLATED
            stream.writestr(entry,b'' if name.endswith('/') else b'opaque synthetic member')
    return output.getvalue()


def old_index(producer,payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as stream:
        rows=[{'path':entry.filename,'compressed_bytes':entry.compress_size,'uncompressed_bytes':entry.file_size,
            'CRC32':format(entry.CRC,'08x'),'method':entry.compress_type} for entry in stream.infolist()]
    return {'passed':True,'network_bytes':len(payload),'sha256':producer.sha(payload),'entries':rows}


def bound(auditor,payload,index,expected):
    rows=(json.dumps(index['entries'],sort_keys=True,separators=(',',':'))).encode()
    return auditor.compare_bound(payload,index,expected,old_count=len(index['entries']),
        old_rows_sha256=auditor.sha(rows),old_whole_bytes=index['network_bytes'],old_whole_sha256=index['sha256'])


def fixture(auditor,producer):
    payload=archive();index=old_index(producer,payload)
    expected=producer.project_archive(payload,index)
    return payload,index,expected


def test_manual_complete_twenty_field_projection_matches_stdlib(auditor,producer):
    payload,index,expected=fixture(auditor,producer)
    result=bound(auditor,payload,index,expected)
    assert result['passed'] and result['complete_projection_equal']
    assert result['projection_sha256']==auditor.sha(auditor.encoded(expected))
    assert result['projection_bytes']==len(auditor.encoded(expected))
    assert result['whole_sha256']==producer.sha(payload) and result['whole_bytes']==len(payload)
    assert result['ordered_directory_sha256']==expected['ordered_directory_sha256']
    assert result['shared_old_fields_sha256']==expected['shared_old_fields_sha256']
    assert result['entry_count']==3 and result['member_decompressions']==0
    assert result['member_contents_decoded'] is result['local_header_or_CRC_content_validation'] is False
    assert result['new_HTTP_calls']==0 and result['persistent_archive_or_extraction_tree'] is False
    assert expected['directory'][1]['is_directory'] and expected['comparison']['full_byte_equivalence']


def test_auditor_has_no_zipfile_or_body_access_and_does_not_mutate_inputs(auditor,producer,monkeypatch):
    payload,index,expected=fixture(auditor,producer);before=copy.deepcopy((index,expected))
    def closed(*args,**kwargs):raise AssertionError('forbidden member or stdlib parser')
    monkeypatch.setattr(zipfile.ZipFile,'open',closed);monkeypatch.setattr(zipfile,'ZipFile',closed)
    assert bound(auditor,payload,index,expected)['passed']
    assert (index,expected)==before


def test_production_known_baseline_is_checked_before_new_directory(auditor,monkeypatch):
    calls=[];monkeypatch.setattr(auditor,'project_directory',lambda *args:calls.append(True))
    bad={'passed':True,'network_bytes':2605104,'sha256':auditor.OLD_ARCHIVE_SHA,
        'entries':[{'path':str(i),'compressed_bytes':0,'uncompressed_bytes':0,'CRC32':'00000000','method':0} for i in range(79)]}
    with pytest.raises(ValueError,match='OLD_DIRECTORY_IDENTITY'):auditor.audit(b'not parsed',bad,{})
    assert calls==[]


def test_whole_byte_equality_and_five_field_similarity_are_distinct(auditor,producer):
    before=archive(('same.m',),comment=b'old');index=old_index(producer,before)
    after=archive(('same.m',),comment=b'new');expected=producer.project_archive(after,index)
    assert bound(auditor,after,index,expected)['passed']
    comparison=expected['comparison']
    assert comparison['five_fields_and_order_equal'] and not comparison['full_byte_equivalence']
    assert comparison['old_omitted_metadata_or_member_contents_unresolved']
    assert comparison['old_extra_fields_individually_compared'] is False


def test_add_remove_change_and_order_are_complete_in_declared_orders(auditor,producer):
    previous=archive(('a.m','b.m','gone.m'));index=old_index(producer,previous)
    payload=archive(('b.m','new.m','a.m'));offset=payload.index(b'PK\x01\x02');changed=bytearray(payload)
    struct.pack_into('<I',changed,offset+16,0x11223344);payload=bytes(changed)
    expected=producer.project_archive(payload,index);assert bound(auditor,payload,index,expected)['passed']
    result=expected['comparison']
    assert [row['path'] for row in result['added']]==['new.m']
    assert [row['path'] for row in result['removed']]==['gone.m']
    assert result['changed'][0]['path']=='b.m' and result['changed'][0]['changes']['CRC32']['new']=='11223344'
    assert [row['path'] for row in result['absolute_ordinal_changes']]==['b.m','a.m']
    assert result['shared_relative_order_changed']


def test_canonical_full_equality_rejects_missing_rows_and_bool_integer_aliases(auditor,producer):
    payload,index,expected=fixture(auditor,producer)
    for changed in (dict(expected,directory=expected['directory'][:-1]),copy.deepcopy(expected)):
        if len(changed['directory'])==3:changed['comparison']['member_contents_decoded']=0
        with pytest.raises(ValueError,match='COMPLETE_PROJECTION_EQUALITY'):bound(auditor,payload,index,changed)


def test_empty_classic_archive_and_eocd_comment_are_valid(auditor,producer):
    payload=archive((),comment=b'opaque comment');index=old_index(producer,payload)
    expected=producer.project_archive(payload,index);result=bound(auditor,payload,index,expected)
    assert result['passed'] and result['entry_count']==0 and expected['directory']==[]
    assert expected['archive']['comment']['bytes']==len(b'opaque comment')


@pytest.mark.parametrize('field,value',((4,65535),(1,1),(5,1048577),(6,1)))
def test_eocd_zip64_disks_directory_bound_and_offset_adjustment_rejected(auditor,producer,field,value):
    payload,index,_=fixture(auditor,producer);end=payload.rfind(b'PK\x05\x06');fields=list(struct.unpack_from('<4s4H2IH',payload,end))
    fields[field]=value;changed=payload[:end]+struct.pack('<4s4H2IH',*fields)+payload[end+22:]
    with pytest.raises(ValueError):bound(auditor,changed,index,{})


@pytest.mark.parametrize('offset,fmt,value',((20,'<I',0xffffffff),(24,'<I',0xffffffff),(42,'<I',0xffffffff),
    (34,'<H',1),(6,'<H',64),(28,'<H',65535)))
def test_central_sentinel_version_disk_and_variable_widths_rejected(auditor,producer,offset,fmt,value):
    payload,index,_=fixture(auditor,producer);central=payload.index(b'PK\x01\x02');changed=bytearray(payload)
    struct.pack_into(fmt,changed,central+offset,value)
    with pytest.raises(ValueError):bound(auditor,bytes(changed),index,{})


def test_duplicate_paths_nul_and_invalid_utf8_are_rejected(auditor,producer):
    payload=archive(('aa.m','bb.m'));index=old_index(producer,payload);central=payload.index(b'PK\x01\x02')
    second=payload.index(b'PK\x01\x02',central+4);duplicate=bytearray(payload);duplicate[second+46:second+50]=b'aa.m'
    with pytest.raises(ValueError):bound(auditor,bytes(duplicate),index,{})
    for raw in (b'a\x00.m',b'\xff\xff.m'):
        changed=bytearray(payload);changed[central+46:central+50]=raw
        if raw.startswith(b'\xff'):struct.pack_into('<H',changed,central+8,0x800)
        with pytest.raises(ValueError):bound(auditor,bytes(changed),index,{})


def test_extra_tlv_bounds_trailing_bytes_and_unknown_method_metadata(auditor,producer):
    payload=archive(('a.m',),extra=b'xyz');index=old_index(producer,payload)
    expected=producer.project_archive(payload,index);assert bound(auditor,payload,index,expected)['passed']
    payload=archive(('a.m',),extra=b'\x99\x00\x05\x00x');index={'passed':True,'network_bytes':22,'sha256':'0'*64,'entries':[]}
    with pytest.raises(ValueError):bound(auditor,payload,index,{})
    payload=archive(('a.m',));index=old_index(producer,payload);central=payload.index(b'PK\x01\x02');changed=bytearray(payload)
    struct.pack_into('<H',changed,central+10,99);struct.pack_into('<H',changed,central+8,1)
    payload=bytes(changed);expected=producer.project_archive(payload,index)
    assert bound(auditor,payload,index,expected)['passed']
    assert expected['directory'][0]['method']==99 and expected['directory'][0]['flag_bits']==1


def test_projection_overflow_keeps_complete_equality_hash_and_count(auditor,producer):
    payload=archive(tuple('long_path_'+str(i)+'_'+'x'*100+'.m' for i in range(512)),extra=b'')
    index={'passed':True,'network_bytes':22,'sha256':'0'*64,'entries':[]}
    expected=producer.project_archive(payload,index);result=bound(auditor,payload,index,expected)
    assert result['passed'] is False and result['failure']=='PROJECTION_CAP'
    assert result['complete_projection_equal'] is True and result['projection_bytes']>262144
    assert result['projection_sha256']==auditor.sha(auditor.encoded(expected)) and result['entry_count']==512


def test_old_index_types_duplicates_and_complete_row_hash_are_bound(auditor,producer):
    payload,index,expected=fixture(auditor,producer)
    for key,value in (('network_bytes',True),('sha256','not SHA')):
        changed=dict(index,**{key:value})
        with pytest.raises(ValueError):bound(auditor,payload,changed,expected)
    bad=copy.deepcopy(index);bad['entries'][1]['path']=bad['entries'][0]['path']
    with pytest.raises(ValueError):bound(auditor,payload,bad,expected)
    bad=copy.deepcopy(index);bad['entries'][0]['compressed_bytes']=False
    with pytest.raises(ValueError):bound(auditor,payload,bad,expected)


def test_body_cap_and_unexplained_tail_reject_before_projection(auditor,producer):
    payload,index,_=fixture(auditor,producer)
    for bad in (payload+b'tail',b'x'*(16777216+1),payload[:-1]):
        with pytest.raises(ValueError):bound(auditor,bad,index,{})


def test_manual_terminal_search_does_not_mistake_opaque_comment_marker_for_eocd(auditor,producer):
    original=archive((),comment=b'hello world');index=old_index(producer,original)
    expected=producer.project_archive(original,index);comment=b'PK\x05\x06 opaque'
    payload=original[:-len(comment)]+comment
    index=dict(index,sha256=auditor.sha(payload));expected=copy.deepcopy(expected)
    expected['archive']['sha256']=auditor.sha(payload)
    expected['archive']['comment']={'bytes':len(comment),'sha256':auditor.sha(comment)}
    # Source ZipFile may reject this valid opaque comment. This only exercises
    # the independent terminal parser; it does not claim Source accepted it.
    assert bound(auditor,payload,index,expected)['passed']


def test_full_projection_hash_and_equality_do_not_allocate_one_whole_encoding(auditor,producer,monkeypatch):
    payload,index,expected=fixture(auditor,producer);expected_sha=auditor.sha(auditor.encoded(expected))
    original=auditor.encoded
    def bounded(value):
        if type(value) is dict and value.get('schema')=='bouhaddou2018_corrected_code_directory_projection_v1':
            raise AssertionError('whole projection allocation')
        return original(value)
    monkeypatch.setattr(auditor,'encoded',bounded)
    result=bound(auditor,payload,index,expected)
    assert result['passed'] and result['projection_sha256']==expected_sha


def test_V2_outer_proof_keeps_the_existing_projection_format(auditor):
    payload=archive(('one.m',))
    with zipfile.ZipFile(io.BytesIO(payload)) as package:
        entries=[{'path':e.filename,'compressed_bytes':e.compress_size,'uncompressed_bytes':e.file_size,
            'CRC32':format(e.CRC,'08x'),'method':e.compress_type} for e in package.infolist()]
    index={'passed':True,'network_bytes':len(payload),'sha256':auditor.sha(payload),'entries':entries}
    projection=auditor.project_directory(payload,index)
    proof=bound(auditor,payload,index,projection)
    assert proof['schema']=='bouhaddou2018_corrected_code_directory_v2_independent_audit'
    assert projection['schema']=='bouhaddou2018_corrected_code_directory_projection_v1'
    assert proof['passed'] and proof['complete_projection_equal']
