"""HTTP/registration guards use fake responses only; no publisher body access."""
import importlib.util
import json
from pathlib import Path

import pytest
import vhcell

ROOT = Path(vhcell.__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('isosplicer_gtf_driver', ROOT/'scripts/reconstruct_isosplicer_gene.py')
driver = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(driver)


class Response:
    def __init__(self, *, status=200, length='6', encoding='identity', content=b'abcdef'):
        self.status=status; self.headers={'Content-Length':length,'Content-Encoding':encoding};self.content=content;self.reads=0
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,n):
        self.reads+=1;part,self.content=self.content[:n],self.content[n:];return part


@pytest.mark.parametrize('change', [{'status':206},{'status':200,'length':None},{'length':'7'},{'encoding':'gzip'}])
def test_wrong_response_rejected_before_body_read(change):
    response=Response(**change)
    with pytest.raises(ValueError):list(driver.fetch_chunks(driver.URL,6,opener=lambda *a,**k:response))
    assert response.reads==0


@pytest.mark.parametrize('content',[b'abcde',b'abcdefg'])
def test_body_requires_exact_publisher_length(content):
    response=Response(content=content)
    with pytest.raises(ValueError):list(driver.fetch_chunks(driver.URL,6,opener=lambda *a,**k:response))


def test_fixed_endpoint_identity_encoding_and_bounded_body_chunks():
    def opener(request,**kwargs):
        assert request.full_url==driver.URL
        assert request.headers['Accept-encoding']=='identity'
        assert 'Range' not in request.headers
        return Response()
    assert b''.join(driver.fetch_chunks(driver.URL,6,opener=opener))==b'abcdef'
    with pytest.raises(ValueError):
        list(driver.fetch_chunks('https://example.test/wrong',6,opener=lambda *a,**k:pytest.fail('Wrong URL requested')))


def plan():
    return {'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED',
            'parser_revision':5,
            'source':{'url':driver.URL,'identity':dict(driver.NATIVE_IDENTITY),'gene_id':'SRSF6'},
            'limits':dict(driver.LIMITS),'input_sha256':{'placeholder':'a'*64},
            'phase_receipt':'phase.json'}


def test_registration_keeps_exact_release_checksums_and_no_biological_defaults():
    driver.validate_plan(plan())


@pytest.mark.parametrize('change',['url','gene','hash','size','memory','output','wall'])
def test_weakening_source_or_resource_contract_rejected(change):
    p=plan()
    if change=='url':p['source']['url']='other'
    if change=='gene':p['source']['gene_id']='PTEN'
    if change=='hash':p['source']['identity']['compressed_MD5']='0'*32
    if change=='size':p['source']['identity']['uncompressed_bytes']+=1
    if change=='memory':p['limits']['RAM_bytes']*=2
    if change=='output':p['limits']['retained_gene_and_metadata_bytes']*=2
    if change=='wall':p['limits']['external_wall_seconds']+=1
    with pytest.raises(ValueError):driver.validate_plan(p)


def test_failed_stream_retains_rejection_without_gene_rows_and_rechecks_inputs(monkeypatch,tmp_path):
    monkeypatch.setattr(driver,'ROOT',tmp_path)
    monkeypatch.setattr(driver,'PHASE','phase.json')
    monkeypatch.setattr(driver,'DEPENDENCIES',['fixture'])
    monkeypatch.setattr(driver,'usage',lambda:{'project_path_visible_bytes':1,'filesystem_free_bytes':2**31})
    monkeypatch.setattr(driver.os,'sched_getaffinity',lambda _: {0},raising=False)
    monkeypatch.setattr(driver.os,'sched_setaffinity',lambda *args:None,raising=False)
    monkeypatch.setattr(driver.resource,'setrlimit',lambda *args:None)
    checks=[]
    monkeypatch.setattr(driver,'authenticate',lambda pins:checks.append(pins))
    def broken_stream(*args,**kwargs):
        yield b''
        raise ValueError('synthetic source failure')
    monkeypatch.setattr(driver,'fetch_chunks',broken_stream)
    p=plan();p['input_sha256']={'fixture':'a'*64}
    (tmp_path/'plan.json').write_text(json.dumps(p))
    with pytest.raises(ValueError,match='synthetic source failure'):
        driver.run('plan.json','b'*64,'fresh')
    failed=json.loads((tmp_path/'fresh/failure.json').read_text())
    assert failed['passed'] is False and failed['unauthenticated_gene_rows_retained'] is False
    assert failed['input_and_protocol_hashes_match_after_failure'] is True
    assert failed['stream_diagnostic']['whole_publisher_identity_verified'] is False
    assert failed['stream_diagnostic']['compressed_bytes_received'] == 0
    assert len(checks)==4
    assert not (tmp_path/'fresh/gene_rows.json').exists()
