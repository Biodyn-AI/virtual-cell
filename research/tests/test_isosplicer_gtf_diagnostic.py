"""Synthetic first-error and budget fixtures; never access the publisher."""
import gzip
import hashlib
import importlib.util
from pathlib import Path

import pytest
import vhcell

ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('gtf_diagnostic',ROOT/'scripts/diagnose_isosplicer_gtf_prefix.py')
diagnostic=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(diagnostic)

VALID=b'NC_000020.11\tBestRefSeq\tgene\t1\t100\t.\t+\t.\tgene_id "OTHER";\n'
BAD=b'NC_000020.11\tBestRefSeq\texon\t1\t50\t.\t+\t.\tgene_id OTHER;\n'


def chunks(content,size=13):
    return (content[i:i+size] for i in range(0,len(content),size))


def test_exact_first_error_row_offsets_and_unauthenticated_scope():
    plaintext=b'# annotation\n'+VALID+BAD+b'never inspect this\n'
    compressed=gzip.compress(plaintext,mtime=0)
    record,row=diagnostic.diagnose(chunks(compressed))
    assert row==BAD and record['row_line_number']==3
    assert record['row_start_uncompressed_byte']==len(b'# annotation\n'+VALID)
    assert record['row_end_uncompressed_byte']==len(b'# annotation\n'+VALID+BAD)
    assert record['row_sha256']==hashlib.sha256(BAD).hexdigest()
    assert record['error']=='Malformed or unsupported GTF attributes'
    assert record['same_error_as_frozen_v2'] is True
    assert record['whole_publisher_MD5_authenticated'] is False
    assert record['accepted_Release109_or_gene_fixture'] is False
    assert record['examined_prefix_sha256']==hashlib.sha256(b'# annotation\n'+VALID+BAD).hexdigest()


def test_first_error_prevents_requesting_another_compressed_chunk():
    first=gzip.compress(BAD,mtime=0)
    def input_chunks():
        yield first
        pytest.fail('Read beyond the first parser error')
    assert diagnostic.diagnose(input_chunks())[1]==BAD


def test_no_error_within_compressed_budget_stops_without_larger_read():
    first=gzip.compress(VALID,mtime=0)
    def input_chunks():
        yield first
        pytest.fail('Read beyond compressed budget')
    record,row=diagnostic.diagnose(input_chunks(),maximum_compressed=len(first))
    assert row is None and record['status']=='BLOCKED_NO_ERROR_WITHIN_COMPRESSED_BOUND'
    assert record['compressed_bytes_received']==len(first)


def test_inflated_budget_is_exact_and_no_bad_later_row_is_reached():
    content=gzip.compress(VALID*100+BAD,mtime=0)
    record,row=diagnostic.diagnose([content],maximum_inflated=len(VALID)*2)
    assert row is None and record['status']=='BLOCKED_NO_ERROR_WITHIN_INFLATED_BOUND'
    assert record['inflated_bytes_produced']==len(VALID)*2


def test_overlong_line_retains_no_partial_or_unbounded_row():
    record,row=diagnostic.diagnose([gzip.compress(b'x'*70000+b'\n',mtime=0)])
    assert row is None and record['status']=='BLOCKED_LINE_BOUND'


def test_first_different_parser_error_is_recorded_without_continuing():
    bad=b'too\tfew\tcolumns\n'
    record,row=diagnostic.diagnose([gzip.compress(bad+BAD,mtime=0)])
    assert row==bad and record['same_error_as_frozen_v2'] is False


@pytest.mark.parametrize('size',[1,17,65536])
def test_chunk_boundaries_preserve_exact_error_row(size):
    assert diagnostic.diagnose(chunks(gzip.compress(VALID+BAD,mtime=0),size))[1]==BAD


class Response:
    def __init__(self,status,headers,content=b'abcdef'):
        self.status=status;self.headers=headers;self.content=content;self.read_sizes=[]
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,n):
        self.read_sizes.append(n);part,self.content=self.content[:n],self.content[n:];return part


@pytest.mark.parametrize('status,headers',[(206,{'Content-Range':'wrong'}),(200,{'Content-Length':'wrong'}),(404,{})])
def test_wrong_range_or_fallback_headers_rejected_before_body(status,headers):
    response=Response(status,headers)
    with pytest.raises(ValueError):
        list(diagnostic.fetch_prefix({},maximum_compressed=6,opener=lambda *a,**k:response))
    assert response.read_sizes==[]


@pytest.mark.parametrize('status',[206,200])
def test_range_and_ignored_range_paths_both_obey_early_close_budget(status):
    headers={'Content-Range':f'bytes 0-5/{diagnostic.ARCHIVE_BYTES}'} if status==206 else {'Content-Length':str(diagnostic.ARCHIVE_BYTES)}
    response=Response(status,headers,b'abcdef' + b'extra remains unread')
    metadata={}
    def opener(request,**kwargs):
        assert request.headers['Range']=='bytes=0-5'
        return response
    assert b''.join(diagnostic.fetch_prefix(metadata,maximum_compressed=6,opener=opener))==b'abcdef'
    assert response.read_sizes==[6]
    assert metadata['status']==status
