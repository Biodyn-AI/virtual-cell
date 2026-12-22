"""Pinned byte-transport checks use fake responses, never a model or network."""
import hashlib
import importlib.util
from pathlib import Path
import pytest
import vhcell
ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('masspy_source',ROOT/'scripts/acquire_masspy_rbc_sources.py')
a=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(a)

class Response:
    status=200
    headers={'Content-Length':'3','Content-Encoding':'identity'}
    def __init__(self,body=b'abc'):self.body=body;self.reads=0
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,n):self.reads+=1;part,self.body=self.body[:n],self.body[n:];return part


def test_exact_length_and_git_blob_identity():
    blob=hashlib.sha1(b'blob 3\0abc').hexdigest()
    assert a.fetch_blob('https://example.test/file',3,blob,opener=lambda *args,**kwargs:Response())==b'abc'

@pytest.mark.parametrize('case',['short','long','hash','status','encoding','length'])
def test_invalid_transport_or_identity_fails_closed(case):
    response=Response(b'ab' if case=='short' else b'abcd' if case=='long' else b'abc')
    response.headers=dict(response.headers)
    if case=='status':response.status=206
    if case=='encoding':response.headers['Content-Encoding']='gzip'
    if case=='length':response.headers['Content-Length']='4'
    blob='0'*40 if case=='hash' else hashlib.sha1(b'blob 3\0abc').hexdigest()
    with pytest.raises(ValueError):a.fetch_blob('https://example.test/file',3,blob,opener=lambda *args,**kwargs:response)
    if case in {'status','encoding','length'}:assert response.reads==0
