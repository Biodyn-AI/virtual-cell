"""Manufactured catalogue pages and HTTP doubles; no live Tark calls."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import urllib.error
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('catalog',ROOT/'scripts/inspect_tark_release_catalog_v1.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)


def row(source='Ensembl',assembly='GRCh38',shortname='102'):
    return dict(assembly=assembly,shortname=shortname,description='fixture release',release_date='2020-11-01',source=source)


def body(rows,next=None,previous=None,count=None):
    return json.dumps(dict(count=len(rows) if count is None else count,next=next,previous=previous,results=rows)).encode()


def test_nullable_five_fields_and_exact_target_tuple_only():
    payload=body([row(),row('EnsemblGenomes'),row(assembly='GRCh38.p14'),row(shortname='0102'),
        dict.fromkeys(('assembly','shortname','description','release_date','source'))])
    parsed=w.parse_page(payload,1)
    assert len(parsed['results'])==5 and [w.is_target(r) for r in parsed['results']]==[True,False,False,False,False]


@pytest.mark.parametrize('change',[{'shortname':102},{'source':{}},{'assembly':'A'*129},
    {'description':'x'*257},{'release_date':'2020-02-30'},{'UTR_sequence':'POISON'}])
def test_unsupported_row_schema_fails_without_source_chunks(change):
    value=row();value.update(change)
    with pytest.raises(ValueError) as caught:w.parse_page(body([value]),1)
    assert 'POISON' not in str(caught.value)


def test_duplicate_JSON_nonfinite_and_unexpected_pagination_reject():
    for payload in [b'{"count":0,"count":0,"next":null,"previous":null,"results":[]}',
        b'{"count":NaN,"next":null,"previous":null,"results":[]}',body([row()],count=True),
        body([row()],count=11),body([row()]*11)]:
        with pytest.raises(ValueError):w.parse_page(payload,1)


def test_next_previous_links_are_exact_scoped_sequential_filters():
    first=w.page_url(1);second=w.page_url(2)
    p=w.parse_page(body([row(shortname=str(i)) for i in range(10)],next=second,count=11),1)
    assert p['next']==second
    assert w.parse_page(body([row()],previous=first,count=11),2,11)['next'] is None
    for invalid in [second.replace('https:','http:'),second.replace('tark.ensembl.org','evil.invalid'),
        second.replace('/release/','/transcript/'),second+'&expand_all=true',second+'&page=2',
        second.replace('GRCh38','GRCh37'),w.page_url(3),second.replace('tark.','name@tark.')]:
        with pytest.raises(ValueError):w.parse_page(body([row()]*10,next=invalid,count=11),1)
    with pytest.raises(ValueError):w.parse_page(body([row()],previous=first,count=12),2,11)


class Response(io.BytesIO):
    def __init__(self,payload,url,status=200,headers=None):
        super().__init__(payload);self.url=url;self.status=status
        self.headers={'Content-Type':'application/json','Content-Encoding':'identity',**(headers or {})}
    def geturl(self):return self.url


def test_bounded_stream_retains_read_prefix_on_failure_and_stops(tmp_path):
    class Broken(Response):
        def read(self,n=-1):
            if self.tell():raise TimeoutError('POISON diagnostic')
            return super().read(min(n,3))
    ledger={'bytes':0};path=tmp_path/'prefix.raw'
    with pytest.raises(ValueError):w.fetch_page(w.page_url(1),path,ledger,lambda request,timeout:Broken(b'abcdef',request.full_url))
    assert path.read_bytes()==b'abc' and ledger['bytes']==3


def test_status_redirect_and_encoding_fail_before_body(tmp_path):
    for index,(status,headers) in enumerate([(302,{}),(403,{}),(200,{'Content-Encoding':'gzip'})]):
        class Poison(Response):
            def read(self,n=-1):pytest.fail('Rejected response body read')
        path=tmp_path/f'{index}.raw'
        with pytest.raises(ValueError):w.fetch_page(w.page_url(1),path,{'bytes':0},
            lambda request,timeout:Poison(b'POISON',request.full_url,status,headers))
        assert path.read_bytes()==b''


def test_raw_cap_reached_without_EOF_is_incomplete_not_truncated(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PAGE_CAP',8);ledger={'bytes':0};path=tmp_path/'cap.raw'
    with pytest.raises(ValueError):w.fetch_page(w.page_url(1),path,ledger,
        lambda request,timeout:Response(b'01234567',request.full_url))
    assert path.read_bytes()==b'01234567' and ledger['bytes']==8


def test_saved_transport_metadata_binds_headers_and_observed_EOF(tmp_path):
    record={};payload=body([row()]);url=w.page_url(1)
    w.fetch_page(url,tmp_path/'page.raw',{'bytes':0},
        lambda request,timeout:Response(payload,url,headers={'Content-Length':str(len(payload))}),record)
    assert record['status']==200 and record['final_url']==url and record['declared_length']==len(payload)
    assert record['headers']['content-type']=='application/json' and record['EOF_observed'] is True
    assert record['transport_complete'] is True


def test_complete_absence_and_partial_positive_evidence_are_separate(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'ROOT',tmp_path)
    monkeypatch.setattr(w,'resources',lambda *a,**k:None)
    result=w.collect({},lambda request,timeout:Response(body([row(shortname='101')]),request.full_url))
    assert result['catalogue_success'] is True and result['target_present'] is False
    other=tmp_path/'other';other.mkdir();monkeypatch.setattr(w,'ROOT',other)
    calls=[]
    def opener(request,timeout):
        calls.append(request.full_url)
        if len(calls)>1:raise urllib.error.HTTPError(request.full_url,503,'fixture',{},None)
        return Response(body([row()]+[row(shortname=str(i)) for i in range(9)],next=w.page_url(2),count=11),request.full_url)
    result=w.collect({},opener)
    assert result['catalogue_success'] is False and result['target_present'] is True and len(calls)==2
    assert result['database_snapshot_equivalence_proved'] is False


def test_contract_profile_is_lazy_and_declares_eight_optional_raws(monkeypatch):
    monkeypatch.setattr(w,'make_opener',lambda:pytest.fail('Live transport constructed'))
    assert w.contracts()['source_configured_page_size']==10
    profile=w.profile_contract();assert profile['maximum_pages']==8 and profile['maximum_raw_bytes']==65536
    plan={**profile,'status':'DRAFT','metadata_contract_sha256':w.contract_digest(w.contracts()),
        'input_sha256':dict.fromkeys(w.INPUTS,'a'*64),'approval_sha256':{},'phase_files':list(w.PHASE_FILES)}
    w.require_plan(plan,frozen=False)
    assert len(w.PHASE_FILES)==20 and len(w.INPUTS)==8
    with pytest.raises(ValueError):w.require_plan(plan)


def test_eighth_page_valid_next9_stops_without_ninth_request(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'ROOT',tmp_path);monkeypatch.setattr(w,'resources',lambda *a,**k:None)
    calls=[]
    def opener(request,timeout):
        calls.append(request.full_url);n=len(calls)
        return Response(body([row(shortname=str(n*10+i)) for i in range(10)],
            next=w.page_url(n+1),previous=w.page_url(n-1) if n>1 else None,count=81),request.full_url)
    result=w.collect({},opener)
    assert len(calls)==8 and result['rows_validated']==80 and result['failure']['code']=='PAGE_LIMIT'
    assert result['target_present'] is None and result['catalogue_complete'] is False


@pytest.mark.parametrize('payload',[b'notJSON',body([row(),row()])])
def test_invalid_page_preserves_known_HTTP200_but_supplies_no_presence(tmp_path,monkeypatch,payload):
    monkeypatch.setattr(w,'ROOT',tmp_path);monkeypatch.setattr(w,'resources',lambda *a,**k:None)
    result=w.collect({},lambda request,timeout:Response(payload,request.full_url))
    assert result['pages'][0]['status']==200 and result['pages'][0]['transport_complete'] is True
    assert result['pages'][0]['validated'] is False and result['target_present'] is None
