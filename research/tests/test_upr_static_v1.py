"""Synthetic transport and immutable-source checks; no network or simulation."""
import hashlib
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('upr_acquirer',ROOT/'scripts/acquire_upr_source_v1.py')
acquirer=importlib.util.module_from_spec(spec);spec.loader.exec_module(acquirer)


def blob(body):
    return hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()


def test_complete_size_and_git_identity_are_both_required():
    acquirer.verify(b'abc',3,blob(b'abc'))
    with pytest.raises(ValueError):acquirer.verify(b'ab',3,blob(b'ab'))
    with pytest.raises(ValueError):acquirer.verify(b'abc',3,blob(b'abd'))


class Response:
    status=200
    headers={'Content-Length':'3','Content-Encoding':'identity'}
    def __init__(self,body):self.body=body;self.requests=[]
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,size):
        self.requests.append(size);head=self.body[:size];self.body=self.body[size:];return head
    def geturl(self):return 'https://example.invalid/pin/file'


def test_body_read_includes_only_one_bounded_sentinel():
    response=Response(b'abcdMORE')
    body,metadata=acquirer.read_response(response,'https://example.invalid/pin/file',3)
    assert body==b'abcd' and sum(response.requests)==4
    assert metadata['status']==200
    with pytest.raises(ValueError):acquirer.verify(body,3,blob(body))


def test_declared_response_identity_and_redirects_reject():
    response=Response(b'abc');response.status=302
    with pytest.raises(ValueError):acquirer.read_response(response,'https://example.invalid/pin/file',3)
    response=Response(b'abc');response.headers={'Content-Length':'4'}
    with pytest.raises(ValueError):acquirer.read_response(response,'https://example.invalid/pin/file',3)
    response=Response(b'abc');response.headers={'Content-Encoding':'gzip'}
    with pytest.raises(ValueError):acquirer.read_response(response,'https://example.invalid/pin/file',3)


def test_budget_counts_other_open_phases_and_private_directory():
    acquirer.check_limits(100,4096,0,2**31,2**33,0)
    with pytest.raises(ValueError):acquirer.check_limits(100,262145,0,2**31,2**33,0)
    with pytest.raises(ValueError):acquirer.check_limits(0,0,2**30,2**31,2**33,0)
    with pytest.raises(ValueError):acquirer.check_limits(0,0,0,2**30,2**33,0)
    with pytest.raises(ValueError):acquirer.check_limits(0,0,0,2**31,6442450943,0)
