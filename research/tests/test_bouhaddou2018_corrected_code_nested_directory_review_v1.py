"""Synthetic one-container fixtures; all inner file contents stay closed."""
import binascii
import copy
import hashlib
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
    path=ROOT/'code_history/review_bouhaddou2018_corrected_code_nested_directory_v1.py'
    spec=importlib.util.spec_from_file_location('manual_nested_directory',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


@pytest.fixture
def reference():
    path=ROOT/'scripts/inspect_bouhaddou2018_corrected_code_directory_v2.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='dc45038cee53c4014253a8a29231bc66d65087d518fffbbd445dea96acc55cd9'
    spec=importlib.util.spec_from_file_location('held_synthetic_metadata_reference',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def package(rows=(('a.m',b'opaque function'),('b.xlsx',b'opaque book')),*,method=zipfile.ZIP_DEFLATED):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',allowZip64=False) as handle:
        for name,value in rows:
            entry=zipfile.ZipInfo(name,(2021,2,3,4,5,6));entry.compress_type=method
            entry.external_attr=0o100600<<16;handle.writestr(entry,value)
    return stream.getvalue()


def index(reference,payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as handle:
        rows=[{'path':entry.filename,'compressed_bytes':entry.compress_size,'uncompressed_bytes':entry.file_size,
            'CRC32':format(entry.CRC,'08x'),'method':entry.compress_type} for entry in handle.infolist()]
    return {'passed':True,'network_bytes':len(payload),'sha256':reference.sha(payload),'entries':rows}


def specimen(auditor,reference,inner=None):
    inner=package() if inner is None else inner;old=index(reference,package((('old.m',b'old'),)))
    outer=package((('S1 Code (2).zip',inner),),method=zipfile.ZIP_STORED)
    metadata=reference.project_archive(outer,old);row=metadata['directory'][0]
    assert format(binascii.crc32(inner),'08x')==row['CRC32']
    header=struct.unpack_from('<4s5H3I2H',outer);start=30+header[9]+header[10];end=start+len(inner)
    selected={'directory_entry':row,'bytes':len(inner),'sha256':reference.sha(inner),
        'data_offset':start,'data_end':end,'local_header_verified':True,'CRC32_verified':True}
    composite={'schema':auditor.PHASE+'_projection','outer':metadata['archive'],
        'selected_container':selected,'inner_projection':reference.project_archive(inner,old)}
    outer_required=copy.deepcopy(metadata['archive'])
    container_required={key:row[key] for key in ('path','method','flag_bits','CRC32','compressed_bytes','uncompressed_bytes','header_offset')}
    container_required.update(raw_name_bytes=row['raw_name']['bytes'],raw_name_sha256=row['raw_name']['sha256'],
        central_extra_bytes=0,central_comment_bytes=0,local_extra_bytes=0,data_offset=start,data_end=end)
    return outer,old,composite,outer_required,container_required


def run(auditor,values):
    payload,old,expected,outer_required,container_required=values
    old_hash=auditor.sha(json.dumps(old['entries'],sort_keys=True,separators=(',',':')).encode())
    return auditor.compare_bound(payload,old,expected,outer_required=outer_required,container_required=container_required,
        old_count=len(old['entries']),old_rows_sha256=old_hash,old_whole_bytes=old['network_bytes'],old_whole_sha256=old['sha256'])


def reseal(auditor,values,payload):
    changed=list(copy.deepcopy(values));changed[0]=payload
    changed[3].update(bytes=len(payload),sha256=auditor.sha(payload));return changed


def test_complete_one_container_manual_proof_matches_two_stdlib_directories(auditor,reference):
    values=specimen(auditor,reference);before=copy.deepcopy(values[1:]);proof=run(auditor,values)
    assert proof['passed'] and proof['complete_projection_equal']
    assert proof['projection_sha256']==auditor.sha(auditor.encoded(values[2]))
    assert proof['projection_bytes']==len(auditor.encoded(values[2]))
    assert proof['outer_sha256']==auditor.sha(values[0]) and proof['outer_bytes']==len(values[0])
    assert proof['selected_container_bytes']==values[2]['selected_container']['bytes']
    assert proof['selected_container_sha256']==values[2]['selected_container']['sha256']
    assert proof['selected_container_local_header_verified'] is proof['selected_container_CRC32_verified'] is True
    assert proof['inner_directory_entries']==2 and proof['inner_ordered_directory_sha256']==values[2]['inner_projection']['ordered_directory_sha256']
    assert proof['container_depth']==proof['selected_container_reads']==1
    assert proof['member_decompressions']==proof['inner_member_reads']==proof['new_HTTP_calls']==0
    assert proof['inner_member_contents_decoded'] is proof['inner_member_LFH_or_CRC_content_validation'] is False
    assert proof['persistent_archive_or_extraction_tree'] is False and values[1:]==before


def test_production_old_baseline_precedes_any_new_parse_or_container_read(auditor,monkeypatch):
    calls=[];monkeypatch.setattr(auditor,'manual_directory',lambda *args:calls.append(True))
    wrong={'passed':True,'network_bytes':2605104,'sha256':auditor.OLD_ARCHIVE_SHA,
        'entries':[{'path':str(i),'compressed_bytes':0,'uncompressed_bytes':0,'CRC32':'00000000','method':0} for i in range(79)]}
    with pytest.raises(ValueError,match='OLD_DIRECTORY_IDENTITY'):auditor.audit(b'unparsed',wrong,{})
    assert calls==[]


def test_production_entry_point_has_exact_hardsealed_outer_and_container(auditor,monkeypatch):
    observed={}
    def seam(*args,**kwargs):observed.update(kwargs);return {'passed':False}
    monkeypatch.setattr(auditor,'compare_bound',seam);auditor.audit(b'',{}, {})
    outer=observed['outer_required'];container=observed['container_required']
    assert outer['bytes']==2875487 and outer['sha256']=='bc262f708a3b0e25947ef6e0c97b64a767e0eac2d7ea333009da5246fad1510f'
    assert container['path']=='S1 Code (2).zip' and container['method']==container['flag_bits']==container['header_offset']==0
    assert container['compressed_bytes']==container['uncompressed_bytes']==2875359 and container['CRC32']=='336621e2'
    assert container['data_offset']==45 and container['data_end']==2875404 and container['local_extra_bytes']==0
    assert observed['old_count']==79 and observed['old_rows_sha256']==auditor.OLD_ROWS_SHA


def test_whole_seal_rejection_precedes_new_directory_parser(auditor,reference,monkeypatch):
    values=list(specimen(auditor,reference));values[3]['sha256']='0'*64;calls=[]
    monkeypatch.setattr(auditor,'manual_directory',lambda *args:calls.append(True))
    with pytest.raises(ValueError,match='OUTER_SEAL'):run(auditor,values)
    assert calls==[]


@pytest.mark.parametrize('offset,kind,value',((0,'<4s',b'bad!'),(4,'<H',21),(6,'<H',8),(8,'<H',8),
    (10,'<H',0),(12,'<H',0),(14,'<I',0),(18,'<I',1),(22,'<I',1),(26,'<H',14),(28,'<H',1)))
def test_each_local_header_field_is_bound_before_container_data(auditor,reference,offset,kind,value):
    values=specimen(auditor,reference);changed=bytearray(values[0]);struct.pack_into(kind,changed,offset,value)
    with pytest.raises(ValueError,match='LOCAL_'):run(auditor,reseal(auditor,values,bytes(changed)))


def test_raw_local_name_span_and_full_content_crc_are_independent_checks(auditor,reference):
    values=specimen(auditor,reference)
    for offset in (30,values[4]['data_offset']):
        changed=bytearray(values[0]);changed[offset]^=1
        with pytest.raises(ValueError,match='LOCAL_|CONTAINER_CRC'):run(auditor,reseal(auditor,values,bytes(changed)))
    changed=list(copy.deepcopy(values));changed[4]['data_end']-=1
    with pytest.raises(ValueError,match='CONTAINER_SPAN'):run(auditor,changed)


def test_outer_descriptor_method_flags_count_and_name_cannot_broaden_selection(auditor,reference):
    values=specimen(auditor,reference)
    for key,value in (('method',8),('flag_bits',1),('path','another.zip')):
        changed=list(copy.deepcopy(values));changed[4][key]=value
        with pytest.raises(ValueError):run(auditor,changed)
    inner=package();outer=package((('S1 Code (2).zip',inner),('extra',b'not selected')),method=zipfile.ZIP_STORED)
    changed=reseal(auditor,values,outer)
    with pytest.raises(ValueError):run(auditor,changed)


def test_inner_members_remain_opaque_even_when_their_compressed_crc_is_wrong(auditor,reference,monkeypatch):
    inner=bytearray(package());header=struct.unpack_from('<4s5H3I2H',inner)
    offset=30+header[9]+header[10];inner[offset]^=0xff
    values=specimen(auditor,reference,bytes(inner))
    def forbidden(*args,**kwargs):raise AssertionError('no member or Source parser calls')
    monkeypatch.setattr(zipfile.ZipFile,'open',forbidden);monkeypatch.setattr(zipfile,'ZipFile',forbidden)
    assert run(auditor,values)['passed']


def test_depth_is_one_and_nested_zip_names_do_not_trigger_recursive_reads(auditor,reference,monkeypatch):
    values=specimen(auditor,reference,package((('deeper.zip',package()),)))
    calls=[];original=auditor.manual_directory
    def watched(payload):calls.append(len(payload));return original(payload)
    monkeypatch.setattr(auditor,'manual_directory',watched)
    proof=run(auditor,values)
    assert proof['passed'] and proof['container_depth']==1 and proof['inner_directory_entries']==1
    assert len(calls)==2 and proof['inner_member_reads']==0


def test_composite_full_equality_is_type_sensitive_and_not_a_favorable_subset(auditor,reference):
    values=list(specimen(auditor,reference));values[2]['selected_container']['CRC32_verified']=1
    with pytest.raises(ValueError,match='COMPLETE_PROJECTION_EQUALITY'):run(auditor,values)
    values=list(specimen(auditor,reference));values[2]['inner_projection']['directory'].pop()
    with pytest.raises(ValueError,match='COMPLETE_PROJECTION_EQUALITY'):run(auditor,values)


def test_projection_overflow_retains_complete_equality_hash_and_width(auditor,reference):
    inner=package(tuple(('long_'+str(i)+'x'*100+'.m',b'opaque') for i in range(512)))
    values=specimen(auditor,reference,inner);proof=run(auditor,values)
    assert proof['passed'] is False and proof['failure']=='PROJECTION_CAP'
    assert proof['complete_projection_equal'] is True and proof['projection_bytes']>262144
    assert proof['projection_sha256']==auditor.sha(auditor.encoded(values[2]))
    assert proof['inner_directory_entries']==512


def test_inner_entry_and_directory_bounds_reject_without_content_checks(auditor,reference):
    inner=bytearray(package());end=len(inner)-22
    struct.pack_into('<H',inner,end+8,513);struct.pack_into('<H',inner,end+10,513)
    # The outer wrapper is valid and CRC-correct for these malformed inner bytes.
    values=list(specimen(auditor,reference))
    outer=package((('S1 Code (2).zip',bytes(inner)),),method=zipfile.ZIP_STORED)
    metadata=reference.project_archive(outer,values[1]);row=metadata['directory'][0]
    values=reseal(auditor,values,outer);values[3]=metadata['archive'];values[4].update(
        compressed_bytes=len(inner),uncompressed_bytes=len(inner),CRC32=row['CRC32'])
    with pytest.raises(ValueError):run(auditor,values)


def test_truncation_rejects_without_invoking_any_inner_parser(auditor,reference,monkeypatch):
    values=specimen(auditor,reference);calls=[]
    monkeypatch.setattr(auditor,'project_directory',lambda *args:calls.append(True))
    for payload in (values[0][:20],values[0][:-1]):
        with pytest.raises(ValueError):run(auditor,reseal(auditor,values,payload))
    assert calls==[]


def test_full_wrapper_crc_is_verified_before_the_inner_directory_is_parsed(auditor,reference,monkeypatch):
    values=specimen(auditor,reference);payload=bytearray(values[0]);payload[values[4]['data_offset']]^=1
    calls=[];original=auditor.manual_directory
    def watched(body):calls.append(len(body));return original(body)
    monkeypatch.setattr(auditor,'manual_directory',watched)
    with pytest.raises(ValueError,match='CONTAINER_CRC'):run(auditor,reseal(auditor,values,bytes(payload)))
    assert calls==[len(payload)]


def test_complete_nested_projection_uses_streamed_canonical_encoding(auditor,reference,monkeypatch):
    values=specimen(auditor,reference);wanted=auditor.sha(auditor.encoded(values[2]));original=auditor.encoded
    def bounded(value):
        if type(value) is dict and value.get('schema')==auditor.PHASE+'_projection':
            raise AssertionError('whole composite encoding allocation')
        return original(value)
    monkeypatch.setattr(auditor,'encoded',bounded)
    assert run(auditor,values)['projection_sha256']==wanted
