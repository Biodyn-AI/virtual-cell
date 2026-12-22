"""Manufactured-only tests for the capacity-only saved publication audit."""

import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest


ROOT=Path(__file__).resolve().parents[1]
NAMES=('master_MCF10A.xlsx','Names.xlsx')


@pytest.fixture
def reviewer():
    path=ROOT/'code_history/review_bouhaddou2018_master_workbooks_saved_v1b.py'
    specification=importlib.util.spec_from_file_location('manufactured_saved_book_audit',path)
    module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    return module


def encoded(value):
    return (json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def fixture(padding=0):
    payloads={name:('manufactured '+name).encode() for name in NAMES}
    projection={'schema':'manufactured_complete_projection','books':[
        {'name':name,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest(),
            'sheets':[{'selected':True,'counts':{'cells':1}}]} for name,body in payloads.items()],
        'uninterpreted_string':'\u00e9'*padding}
    complete=encoded(projection)
    return payloads,projection,len(complete),hashlib.sha256(complete).hexdigest()


def test_same_complete_object_exceeds_old_cap_but_fits_new_cap(reviewer):
    payloads,projection,width,digest=fixture(70000)
    assert 393216<width<1048576
    answer=reviewer.compare_bound(payloads,projection,width,digest,lambda supplied:projection)
    assert answer['passed'] and answer['known_projection_verified'] and answer['whole_projection_compared']
    assert answer['projection_bytes']==width and answer['projection_sha256']==digest
    # Historical false records are authenticated by the source caller, not by
    # this RAM-only proof. The audit must not claim to have reopened them.
    assert 'original_source_stage_passed' not in answer
    assert 'original_independent_audit_passed' not in answer
    assert answer['old_cap_audit_called'] is False


@pytest.mark.parametrize('change',('missing_book','changed_cell','favorable_subset'))
def test_complete_equality_rejects_all_mismatches(reviewer,change):
    payloads,projection,width,digest=fixture();expected=copy.deepcopy(projection)
    if change=='missing_book':expected['books'].pop()
    elif change=='changed_cell':expected['uninterpreted_string']='changed'
    else:expected={'books':expected['books']}
    with pytest.raises(ValueError,match='COMPLETE_PROJECTION_EQUALITY'):
        reviewer.compare_bound(payloads,expected,width,digest,lambda supplied:projection)


@pytest.mark.parametrize('width_delta,wrong_digest',((1,False),(0,True)))
def test_known_identity_mismatch_is_false_after_full_comparison(reviewer,width_delta,wrong_digest):
    payloads,projection,width,digest=fixture()
    answer=reviewer.compare_bound(payloads,projection,width+width_delta,'0'*64 if wrong_digest else digest,
        lambda supplied:projection)
    assert answer['passed'] is False and answer['known_projection_verified'] is False
    assert answer['failure']=='KNOWN_PROJECTION_IDENTITY'
    assert answer['whole_projection_compared'] is True
    assert answer['projection_bytes']==width and answer['projection_sha256']==digest


def test_overflow_is_false_and_retains_complete_hash_without_a_subset(reviewer):
    payloads,projection,width,digest=fixture(180000)
    assert width>1048576
    answer=reviewer.compare_bound(payloads,projection,width,digest,lambda supplied:projection)
    assert answer['passed'] is False and answer['failure']=='PROJECTION_CAP'
    assert answer['known_projection_verified'] and answer['whole_projection_compared']
    assert answer['projection_bytes']==width and answer['projection_sha256']==digest


def test_late_encoding_failure_never_returns_a_success(reviewer):
    class LateList(list):
        def __iter__(self):
            yield 1
            raise RuntimeError('manufactured late encoding failure')
    payloads,projection,_,_=fixture();projection['late']=LateList([1,2])
    with pytest.raises(RuntimeError,match='late encoding failure'):
        reviewer.compare_bound(payloads,projection,100,'a'*64,lambda supplied:projection)


def test_book_descriptors_are_bound_to_supplied_immutable_bytes(reviewer):
    payloads,projection,width,digest=fixture();changed=dict(payloads);changed[NAMES[0]]+=b'changed'
    with pytest.raises(ValueError,match='BOOK_PAYLOAD_BINDING'):
        reviewer.compare_bound(changed,projection,width,digest,lambda supplied:projection)
    with pytest.raises(ValueError):reviewer.compare_bound({NAMES[0]:payloads[NAMES[0]]},projection,width,digest,lambda _:projection)
    with pytest.raises(ValueError):reviewer.compare_bound({**payloads,NAMES[0]:bytearray(payloads[NAMES[0]])},
        projection,width,digest,lambda _:projection)


def test_production_entry_uses_only_the_fixed_complete_identity(reviewer,monkeypatch):
    captured=[];validated=[]
    def compare(*args):captured.append(args);return {'passed':False}
    monkeypatch.setattr(reviewer,'compare_bound',compare)
    monkeypatch.setattr(reviewer,'require_known_payloads',lambda payloads:validated.append(payloads))
    payloads,projection,_,_=fixture();answer=reviewer.audit(payloads,projection)
    assert answer=={'passed':False,'known_book_payloads_verified':True} and validated==[payloads]
    assert captured[0][2:4]==(881409,'ffbc70166013e4bb65ac07120e965f314b04f7976704826bafb56861fcf8cea1')
    assert captured[0][4] is reviewer.PROJECTOR


def test_known_RAM_identity_failure_precedes_the_held_parser(reviewer,monkeypatch):
    calls=[];monkeypatch.setattr(reviewer,'PROJECTOR',lambda payloads:calls.append(payloads))
    payloads={name:b'x'*row['bytes'] for name,row in reviewer.KNOWN_BOOKS.items()}
    with pytest.raises(ValueError,match='KNOWN_BOOK_PAYLOAD'):reviewer.audit(payloads,{})
    assert calls==[]
    payloads[NAMES[0]]=b'short'
    with pytest.raises(ValueError,match='KNOWN_BOOK_PAYLOAD'):reviewer.audit(payloads,{})
    assert calls==[]


def small_books():
    namespace='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rid='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    package_ns='http://schemas.openxmlformats.org/package/2006/relationships'
    payloads={}
    for name,labels in ((NAMES[0],('gene','cellparams','tlparams')),(NAMES[1],('labels',))):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            registry='<workbook xmlns="'+namespace+'" xmlns:r="'+rid+'"><sheets>'+''.join(
                '<sheet name="'+label+'" sheetId="'+str(index)+'" r:id="r'+str(index)+'"/>'
                for index,label in enumerate(labels,1))+'</sheets></workbook>'
            relationships='<Relationships xmlns="'+package_ns+'">'+''.join(
                '<Relationship Id="r'+str(index)+'" Type="'+rid+'/worksheet" Target="worksheets/sheet'+str(index)+'.xml"/>'
                for index in range(1,len(labels)+1))+'</Relationships>'
            archive.writestr('xl/workbook.xml',registry);archive.writestr('xl/_rels/workbook.xml.rels',relationships)
            for index in range(1,len(labels)+1):
                archive.writestr('xl/worksheets/sheet'+str(index)+'.xml','<worksheet xmlns="'+namespace+'"><sheetData>'
                    '<row r="1"><c r="A1" t="str"><v>literal 001</v></c></row></sheetData></worksheet>')
        payloads[name]=stream.getvalue()
    return payloads


def test_real_held_projector_on_manufactured_books_preserves_old_globals(reviewer):
    projector=reviewer.PROJECTOR
    assert projector.__name__=='project_workbooks'
    legacy=projector.__globals__;before={key:id(value) for key,value in legacy.items()}
    payloads=small_books();projection=projector(payloads);complete=encoded(projection)
    answer=reviewer.compare_bound(payloads,projection,len(complete),hashlib.sha256(complete).hexdigest(),projector)
    assert answer['passed']
    # Production refuses this different complete fixture instead of adopting it.
    with pytest.raises(ValueError,match='KNOWN_BOOK_PAYLOAD'):reviewer.audit(payloads,projection)
    assert {key:id(value) for key,value in legacy.items()}==before
