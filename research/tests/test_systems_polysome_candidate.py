"""Artificial headers and public specimen metadata, never real measurement bodies."""
from email.message import Message
import gzip
from hashlib import sha256
from io import BytesIO

import pytest

from scripts import systems_polysome_candidate as subject

archived = pytest.mark.skipif(not (subject.ROOT/"sources.json").exists(),reason="Needs the 832 metadata archive")


class Part(BytesIO):
    def __init__(self,body,start,source,total):
        super().__init__(body)
        self.url = source
        self.status = 206
        self.headers = Message()
        self.headers["Content-Range"] = f"bytes {start}-{start+len(body)-1}/{total}"
        self.headers["Content-Length"] = str(len(body))
        self.headers["Last-Modified"] = "Mon, 01 Jan 2024 03:00:00 GMT"


class Artificial:
    def __init__(self,site,header,fault=None):
        self.site = site
        self.url = subject.SOURCES[site]
        self.raw = header+b"PRIVATE"*1000
        self.blob = (gzip.compress(self.raw,mtime=0) if site!="Curitiba" else self.raw)+bytes(4096)
        self.fault = fault
        self.parts = []

    def open(self,request,timeout):
        start = 128*len(self.parts)
        assert request.full_url==self.url and request.get_header("Range")==f"bytes={start}-{start+127}"
        part = Part(self.blob[start:start+128],start,self.url,subject.SIZES[self.site])
        if self.site=="NCBI" and self.fault!="timestamp":
            part.headers.replace_header("Last-Modified",subject.MODIFIED)
        if self.fault=="status":
            part.status = 200
        if self.fault=="redirect":
            part.url = "https://example.org"
        if self.fault=="range":
            part.headers["Content-Range"] = "bytes 0-127/128"
        if self.fault=="compression":
            part.headers["Content-Encoding"] = "gzip"
        if self.fault=="short":
            part.truncate(20)
        if self.fault=="modified" and start:
            part.headers.replace_header("Last-Modified","alt")
        self.parts.append(part)
        return part


@pytest.mark.parametrize("site",["Tohoku","Curitiba"])
def test_minimal_header(site):
    titles = ["gene"]+[f"TECH_{k:03d}_sample" for k in range(84)]
    header = ("\t".join(titles)+"\r\n").encode()
    opener = Artificial(site,header)
    note = subject.inspect(site,opener)
    assert note["header"]==titles and note["header_sha256"]==sha256(header).hexdigest()
    assert "PRIVATE" not in str(note) and len(note["ranges"])==len(opener.parts)>1
    consumed = sum(block["consumed"] for block in note["ranges"])
    if site=="Curitiba":
        assert consumed==len(header)
    else:
        assert consumed<len(opener.blob)-4096
    assert (len(opener.parts)-1)*128<consumed<=len(opener.parts)*128


@pytest.mark.parametrize("fault",["status","redirect","range","compression","short","modified"])
def test_refuse_bad_ranges(fault):
    source = Artificial("Curitiba",b"header"*80+b"\n",fault)
    with pytest.raises(ValueError):
        subject.inspect("Curitiba",source)


@pytest.mark.parametrize("site",["Curitiba","Tohoku"])
def test_stop_before_data_when_header_is_unusable(site):
    source = Artificial(site,b"x"*5000)
    with pytest.raises(ValueError):
        subject.inspect(site,source)
    assert len(source.parts)<=16


def test_mapping_order_and_failures():
    slots = [{"run":"A"},{"run":"B"}]
    mapped = subject.assign(["x","B","A"],["x"],slots,"run")
    assert [r["column"] for r in mapped]==[2,1]
    for labels in (["x","A","A"],["x","A"],["x","A","C"],["x","A","B","C"]):
        with pytest.raises(ValueError):
            subject.assign(labels,["x"],slots,"run")

@archived
def test_inventory():
    metadata = subject.load()
    sites = subject.enroll(metadata)
    assert set(sites)=={"Tohoku","Curitiba"}
    assert len(sites["Tohoku"]["slots"])==8
    slots = sites["Curitiba"]["slots"]
    assert len(slots)==36
    assert sum(s["use"]=="primary" for s in slots)==12
    assert sum(s["use"]=="sensitivity" for s in slots)==6
    assert sum(s["use"]=="excluded" for s in slots)==18


@pytest.mark.parametrize("file,find,replace",[
    ("Curitiba.tsv","TL01_ADI_Total","TL01_OST_Total"),
    ("Curitiba.tsv","ERR2217966","ERR2217967"),
    ("Curitiba.tsv","FIOCRUZ","Other entity"),
    ("atlas.tsv","TL01","TL10"),
    ("samples.txt","Input-C-1","Input-T-1"),
    ("samples.txt","Polysome bound RNA","Total RNA"),
    ("series.txt","biologically duplicated","unconfirmed"),
    ("Tohoku.tsv","SRX14967241","SRX14967240"),
    ("Tohoku.tsv","Homo sapiens","Unknown"),
    ("Curitiba.json","Marcon BH","Alam M"),
])
@archived
def test_reject_specimen_conflicts(file,find,replace):
    records = subject.load()
    assert find in records[file]
    records[file] = records[file].replace(find,replace,1)
    with pytest.raises(ValueError):
        subject.enroll(records)

@pytest.mark.parametrize("payload,signature",[
    (b"\xff\xfeX\0","UTF-16LE"),(b"\xfe\xff\0X","UTF-16BE"),(b"PK\x03\x04","ZIP"),
    (b"\xd0\xcf\x11\xe0","OLE"),(b"\x1f\x8b\x08\x00","GZIP"),(b"data","unknown")])
def test_magic_only(payload,signature):
    source = Artificial("Tohoku",payload+b"PRIVATE\n")
    record = subject.inspect("Tohoku",source,signature=True)
    assert record["format"]==signature and record["decoded"]==4
    assert "PRIVATE" not in str(record) and "header" not in record

def test_ncbi_range_and_timestamps():
    source = Artificial("NCBI",b"GeneID"+b"".join(f"\tGSM{k}".encode() for k in range(8))+b"\n")
    record = subject.inspect("NCBI",source)
    assert record["url"]==subject.SOURCES["NCBI"] and len(record["header"])==9
    assert "PRIVATE" not in str(record)
    with pytest.raises(ValueError):
        subject.inspect("NCBI",Artificial("NCBI",b"x"*1000,"timestamp"))
    with pytest.raises(ValueError):
        subject.inspect("NCBI",Artificial("NCBI",b"unused","redirect"))


@pytest.mark.parametrize("damage",["none","status","size","source","stale","listing"])
def test_authorized_metadata_only(damage):
    url = subject.SOURCES["NCBI"]
    modified = subject.MODIFIED
    listing = {"contains_filename":True,"challenge":False}
    checks = [
        dict(status=200,method="HEAD",url=url,response={"Accept-Ranges":"bytes","Content-Type":"application/x-gzip",
             "Last-Modified":modified,"Content-Length":"430321"}),
        dict(status=206,method="HEAD",url=url,response={"Accept-Ranges":"bytes","Content-Type":"application/x-gzip",
             "Last-Modified":modified,"Content-Length":"128","Content-Range":"bytes 0-127/430321"})]
    if damage=="status": checks[1]["status"]=200
    if damage=="size": checks[1]["response"]["Content-Range"]="bytes 0-127/999999"
    if damage=="source": checks[0]["url"]=subject.SOURCES["Tohoku"]
    if damage=="stale": checks[1]["response"]["Last-Modified"]="unknown"
    if damage=="listing": listing["contains_filename"]=False
    if damage=="none":
        subject.approve(dict(listing=listing,checks=checks))
    else:
        with pytest.raises(ValueError):
            subject.approve(dict(listing=listing,checks=checks))


@pytest.mark.parametrize("site",["Tohoku","Curitiba"])
@archived
def test_binding_distinct_annotation_counts(site):
    metadata = subject.enroll(subject.load())[site]
    rows = metadata["slots"]
    field = "run" if site=="Curitiba" else "library_name"
    prefix = ["Gene ID","Gene Name"] if site=="Curitiba" else ["GeneID"]
    titles = prefix+[item[field] for item in reversed(rows)]
    by_position = subject.bind(site,titles,rows)
    assert len(by_position)==len(rows)
    assert all(titles[r["column"]]==r[field] for r in by_position)
    for wrong in [titles+["extra"],titles[:-1],["acquisition"]+titles[1:],titles[:-1]+[titles[-2]]]:
        with pytest.raises(ValueError):
            subject.bind(site,wrong,rows)

@archived
def test_signed_selection():
    note = subject.issue()
    assert note["study"]==832 and note["eligible"] and note["outcomes_authorized"] is False
    assert note["original_tohoku"]["status"]=="unresolved"
    for site,n in (("Tohoku",2),("Curitiba",3)):
        block = note["sites"][site]
        assert block["url"]==subject.SOURCES["NCBI" if n==2 else "Curitiba"]
        assert sum(r["use"]=="primary" for r in block["slots"])==4*n
        for row in block["slots"]:
            key = row["library_name" if site=="Tohoku" else "run"]
            assert block["header"][row["column"]]==key
    assert all(r["column"] in (1,5) for r in note["sites"]["Tohoku"]["slots"]
               if r["arm"]=="control" and r["fraction"]=="input")


@pytest.mark.parametrize("filename",["Tohoku.signature.json","Curitiba.header.json","NCBI.header.json"])
@archived
def test_reject_modified_header(monkeypatch,filename):
    monkeypatch.setitem(subject.HEADERS,filename,"a"*64)
    with pytest.raises(ValueError):
        subject.issue()
