"""Synthetic-only tests for the study 710 acquisition boundary."""
from email.message import Message
import gzip
from io import BytesIO
import zlib

import numpy as np
import pytest

from scripts import systems_polysomes_acquire as a


def lock(tmp_path):
    repo,base = tmp_path/"repo",tmp_path/"analyses"
    doc = dict(study=711,sites=list(a.SITES),methods=["integrated","704.recruitment","696.joint"])
    for root,mail,required in [(repo,"files",a.REQUIRED),(base,"archives",a.ARCHIVES)]:
        doc[mail] = {}
        for file in [*required,"additional.md"]:
            path = root/file
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(file)
            doc[mail][file] = a.sha(path)
    doc["protocol"] = doc["files"][a.PROTOCOL]
    return doc,repo,base


@pytest.mark.parametrize("bad",["file","archive","method","protocol","omitted","study","site"])
def test_verify_every_locked_file(tmp_path,bad):
    d,r,b = lock(tmp_path)
    a.verify_lock(d,r,b)
    if bad=="file":
        (r/"additional.md").write_text("different")
    elif bad=="archive":
        (b/"additional.md").write_text("different")
    elif bad=="method":
        d["methods"].append("integrated")
    elif bad=="protocol":
        d["protocol"] = "0"*64
    elif bad=="omitted":
        d["archives"].pop(a.ARCHIVES[0])
    elif bad=="study":
        d["study"] = "711"
    else:
        d["sites"].reverse()
    with pytest.raises(ValueError):
        a.verify_lock(d,r,b)


@pytest.mark.parametrize("path",["../other","/tmp/other","scripts/../extra","./extra","a//b"])
def test_canonical_paths(tmp_path,path):
    with pytest.raises(ValueError):
        a.safe(tmp_path,path)


def test_duplicate_json_keys_and_wrong_digest(tmp_path):
    manifest = tmp_path/"lock.json"
    manifest.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError):
        a.receipt(manifest,a.sha(manifest))
    manifest.write_text('{"a":1}')
    with pytest.raises(ValueError):
        a.receipt(manifest,"0"*64)
    assert a.receipt(manifest,a.sha(manifest))=={"a":1}


def test_opt_in_and_fixture_separation(monkeypatch,tmp_path):
    monkeypatch.setattr(a,"preflight",lambda pin:pytest.fail("Premature access"))
    with pytest.raises(ValueError):
        a.acquire("0"*64,authorize=False)
    with pytest.raises(ValueError):
        a.load_packet(tmp_path,"Brown","0"*64)
    with pytest.raises(ValueError):
        a.load_packet(a.LIVE,"Other","0"*64)


def blob(name,payload,mtime=0):
    stream = BytesIO()
    with gzip.GzipFile(filename=name,fileobj=stream,mode="wb",mtime=mtime) as f:
        f.write(payload)
    return stream.getvalue()


def test_gzip_content_and_global_duplicates():
    gsm = "GSM123456"
    first = blob(gsm,b"synthetic")
    seen = (set(),set())
    assert a.inspect_body(first,gsm,seen)==a.digest(b"synthetic")
    for candidate in (first,blob("other",b"synthetic",1)):
        with pytest.raises(ValueError):
            a.inspect_body(candidate,gsm,seen)
    corrupt = first[:-1]+bytes([first[-1]^1])
    for candidate in (b"",first+first,first+b"junk",first[:-2],corrupt,blob(gsm,b""),
                      blob("GSM567890",b"label"),blob(gsm,b"GSM123457"),
                      blob(gsm,"GSM123457".encode("utf-16be")),zlib.compress(b"not gzip")):
        with pytest.raises(ValueError):
            a.inspect_body(candidate,gsm,(set(),set()))


def test_bounded_expansion(monkeypatch):
    monkeypatch.setattr(a,"LIMIT",100)
    with pytest.raises(ValueError):
        a.inspect_body(gzip.compress(b"A"*2000),"GSM123456",(set(),set()))


def test_transport_identity_and_lengths():
    url = "https://example.invalid/GSM123456.txt.gz"

    def simulate(status=200,final=url,**metadata):
        stream = BytesIO(b"abc")
        stream.status,stream.url,stream.headers = status,final,Message()
        for key,value in metadata.items():
            stream.headers[key] = value
        return a.read_response(stream,url,"GSM123456")
    assert simulate(**{"Content-Length":"3"})==b"abc"
    for kwargs in ({"status":206},{"final":url+"?other"},{"Content-Range":"anything"},
                   {"Content-Length":"4"},{"Content-Encoding":"gzip"},
                   {"Content-Disposition":'attachment; filename="GSM123458.txt.gz"'},
                   {"Content-Location":"other.gz"},{"X-Label":"GSM123457"}):
        with pytest.raises(ValueError):
            simulate(**kwargs)


def test_deterministic_packets_and_order(tmp_path):
    x = dict(site=np.array("Trento"),features=np.array([1.,np.nan]))
    assert a.serialize(x)==a.serialize(dict(reversed(list(x.items()))))
    path = tmp_path/"first.npz"
    path.write_bytes(a.serialize(x))
    y = a.read_npz(path,a.sha(path))
    np.testing.assert_equal(y["features"],x["features"])
    path.write_bytes(b"other")
    with pytest.raises(ValueError):
        a.read_npz(path,a.digest(a.serialize(x)))


def test_role_address_contract():
    gsm = "GSM123456"
    record = dict(gsm=gsm,platform="GPL6480",
                  url="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM123nnn/GSM123456/suppl/GSM123456.txt.gz")
    assert a.filename("Trento",record)=="GSM123456.txt.gz"
    for bad in (dict(record,gsm="GSM123457"),dict(record,platform="GPL6244"),
                dict(record,url=record["url"]+"?redirect")):
        with pytest.raises(ValueError):
            a.filename("Trento",bad)
