import gzip
import pytest
from scripts.collect1106 import verify, geo_files, url_for


def test_reject_short_or_web_response(tmp_path):
    path=tmp_path/'matrix.gz'
    path.write_bytes(gzip.compress(b'example'))
    assert len(verify(path,path.stat().st_size))==64
    with pytest.raises(ValueError):
        verify(path,1)
    path.write_bytes(b'<!doctype html>Denied')
    with pytest.raises(ValueError):
        verify(path,None)


def test_select_exact_series():
    url=url_for('GSE12345','GSE12345_counts.tsv.gz')
    assert url=='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE12nnn/GSE12345/suppl/GSE12345_counts.tsv.gz'
    assert geo_files('!Series_supplementary_file = '+url.replace('https','ftp')+'\r\n')==['GSE12345_counts.tsv.gz']
    with pytest.raises(ValueError):
        url_for('GSE12345','../GSE12345_counts.gz')


def test_preserve_archived_rds_bytes_when_provider_marks_x_gzip(tmp_path,monkeypatch):
    from scripts.collect1106 import acquire
    import requests
    from urllib3.response import HTTPResponse
    from io import BytesIO
    payload=gzip.compress(b'example'*300)
    def get(*args,**kwargs):
        response=requests.Response()
        response.status_code=200
        response.headers.update({'Content-Length':str(len(payload)),'Content-Encoding':'x-gzip'})
        response.raw=HTTPResponse(body=BytesIO(payload),headers=response.headers,preload_content=False)
        return response
    monkeypatch.setattr(requests,'get',get)
    monkeypatch.setattr('scripts.collect1106.time.sleep',lambda s:None)
    acquire(tmp_path,'one.rds',['https://example.com/a'],max_bytes=200)
    assert (tmp_path/'one.rds').read_bytes()==payload
