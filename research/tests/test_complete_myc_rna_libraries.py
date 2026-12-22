import io
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from quantify_complete_myc_libraries import select_mates


def test_official_paired_objects_require_two_distinct_matching_run_mates():
    row={'run_accession':'SRR100','library_layout':'PAIRED','study_accession':'PRJNA1189550','read_count':'3',
         'fastq_ftp':'ftp.sra.ebi.ac.uk/a/SRR100_1.fastq.gz;ftp.sra.ebi.ac.uk/a/SRR100_2.fastq.gz',
         'fastq_bytes':'100;120','fastq_md5':'a'*32+';'+'b'*32}
    mates=select_mates(row)
    assert [p['bytes'] for p in mates]==[100,120]
    row['fastq_ftp']=row['fastq_ftp'].replace('SRR100_2','SRR101_2')
    with pytest.raises(ValueError):
        select_mates(row)


def test_range_identity_and_length_are_verified_before_the_bytes_reach_the_paired_reader():
    from quantify_complete_myc_libraries import checked_range
    response=io.BytesIO(b'abc')
    response.status=206
    response.headers={'Content-Range':'bytes 4-6/7','ETag':'"abc"'}
    assert checked_range(response,4,6,7,'"abc"')==b'abc'
    response.seek(0)
    with pytest.raises(ValueError):
        checked_range(response,4,6,8,'"abc"')


def test_truncated_connection_retries_without_writing_partial_bytes(monkeypatch):
    import http.client
    import quantify_complete_myc_libraries as workflow
    def response():
        r=io.BytesIO(b"abc")
        r.status=206
        r.headers={"Content-Range":"bytes 4-6/7","ETag":'"abc"'}
        return r
    attempts=[]
    def fetch(request, timeout):
        attempts.append(request.get_header("Range"))
        if len(attempts)==1:
            raise http.client.IncompleteRead(b"a", 2)
        return response()
    monkeypatch.setattr(workflow.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(workflow.time, "sleep", lambda _: None)
    assert workflow.fetch_range("https://example.invalid/source", 4, 6, 7, '"abc"')==b"abc"
    assert attempts==["bytes=4-6", "bytes=4-6"]
