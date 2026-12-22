"""Study 835. Artificial assay bytes and a mock transport, with no network calls."""
from copy import deepcopy
from email.message import Message
import gzip
from io import BytesIO

import numpy as np
import pytest

from scripts import systems_polysome_candidate_reader as c


def test_source_and_panel_columns():
    specs = c.specification()
    assert set(specs)=={"Tohoku","Curitiba"} and specs["Tohoku"]["size"]==430321
    assert specs["Curitiba"]["size"]==6088367
    assert specs["Tohoku"]["columns"]=={"Tohoku":(1,5,2,6,3,7,4,8)}
    assert specs["Curitiba"]["columns"]=={
        "Curitiba":(31,3,20,34,21,2,19,33,7,36,35,4),
        "CuritibaO":(31,3,20,34,21,2,6,14,8,30,5,29)}
    assert c.stamp()[c.DESIGN]==c.DESIGN_PIN


@pytest.mark.parametrize("damage",["missing","reuse","column","header","donor","assignment","treatment","alias"])
def test_changed_design(monkeypatch,damage):
    record = c.receipt(c.REPO/c.DESIGN,c.DESIGN_PIN)
    entry = record["sites"]["Curitiba"]
    a,b = entry["slots"][:2]
    if damage=="missing": entry["slots"].pop()
    if damage=="reuse": a["sample"]=b["sample"]
    if damage=="column": a["column"]=b["column"]
    if damage=="header": entry["header"][0]="other"
    if damage=="donor": a["donor"]="unused"
    if damage=="assignment": a["use"]="unknown"
    if damage=="treatment": a["arm"]="unknown"
    if damage=="alias": entry["url"]=record["original_tohoku"]["url"]
    monkeypatch.setattr(c,"receipt",lambda *_:record)
    with pytest.raises(ValueError):
        c.specification()


@pytest.mark.parametrize("token",["","-1","+1",".5","2.0","1e3","1,002","nan","NaN","Inf"," 1","1 ","５",str(2**53)])
def test_bad_count(token):
    with pytest.raises(ValueError):
        c.integer(token)


def test_counts_keep_exact_zero_and_max():
    assert c.integer("0")==0 and c.integer(str(2**53-1))==2**53-1


def sample_ref(n=5):
    genes = tuple(f"G{j}" for j in range(n))
    ids = {f"ENSG{5000+j:011d}":j for j in range(n)}
    names = {g:{g} for g in genes}
    names["OLD"] = {genes[0]}
    names["BOTH"] = {genes[1],genes[2]}
    return c.roster.Reference(genes,tuple(str(1+j%22) for j in range(n)),ids,
                              {g:j for j,g in enumerate(genes)},set(genes),names,
                              {str(j+5000):j for j in range(n)})


def test_unique_primary_keys_only():
    ref = sample_ref()
    a,b,d,e,f = list(ref.stable)
    keys = [a+".1",b,d,d+".2",e,f,"ENSG00000001111"]
    names = ["OLD","BOTH","G2","G2","G0","","G4"]
    assert c.match("Curitiba",keys,names,ref)=={0:0,4:5}
    assert c.match("Curitiba",[a,a+";"+b,b],[""]*3,ref)=={}
    assert c.match("Tohoku",["5000","5001","5001","5002;5003","5003"],[""]*5,ref)=={0:0}
    assert c.match("Tohoku",[a,"G0","5001"],[""]*3,ref)=={1:2}
    with pytest.raises(ValueError):
        c.match("Tohoku",["1","2","3"],[""]*3,ref)


class Transfer(BytesIO):
    def __init__(self,body,spec):
        super().__init__(body)
        self.status,self.url,self.headers = 200,spec["url"],Message()
        self.headers["Content-Length"] = str(spec["size"])
        self.headers["Last-Modified"] = spec["modified"]
        if spec["etag"]:
            self.headers["ETag"] = spec["etag"]


class Offline:
    def __init__(self,responses):
        self.responses = responses

    def open(self,request,timeout):
        assert request.get_header("Accept-encoding")=="identity"
        return self.responses[request.full_url]


@pytest.mark.parametrize("damage",["status","length","short","over","mtime","etag","encoding","range","wrong_url","redirect"])
def test_bad_transfers(monkeypatch,damage):
    specs = c.specification()
    entry = specs["Curitiba"]
    entry["size"] = 20
    stream = Transfer(b"A"*20,entry)
    if damage=="status": stream.status=206
    if damage=="length": stream.headers["Content-Length"]="20"
    if damage=="short": stream.truncate(19)
    if damage=="over": stream = Transfer(b"A"*21,entry)
    if damage=="mtime": stream.headers.replace_header("Last-Modified","changed")
    if damage=="etag": stream.headers.replace_header("ETag","bad")
    if damage=="encoding": stream.headers["Content-Encoding"]="gzip"
    if damage=="range": stream.headers["Content-Range"]="partial"
    if damage=="wrong_url": stream.url="https://example.org"
    if damage=="redirect": stream.headers["Location"]="https://example.org"
    monkeypatch.setattr(c,"specification",lambda:specs)
    monkeypatch.setattr(c,"build_opener",lambda *_:Offline({entry["url"]:stream}))
    monkeypatch.setattr(c,"decode",lambda *a:pytest.fail("body decoded before transfer authentication"))
    with pytest.raises(ValueError):
        c.fetch("Curitiba")


def test_unknown_and_mixed_bodies():
    with pytest.raises(ValueError):
        c.fetch("CuritibaO")
    for item in ({},{"Curitiba":b"x"},{"Tohoku":b"x","Curitiba":b"y"},{"Tohoku":"x","Curitiba":b"y"}):
        with pytest.raises(ValueError):
            c.read(item)


def fixture(specs,ref):
    # Distinct synthetic integers encode gene and physical column. Reverse Curitiba row order.
    bodies = {}
    for site,spec in specs.items():
        plain = "\t".join(spec["header"])+"\n"
        rows = []
        order = list(range(len(ref.genes)))
        if site=="Curitiba":
            order.reverse()
        for i in order:
            prefix = [str(5000+i)] if site=="Tohoku" else [f"ENSG{5000+i:011d}.3",f"G{i}"]
            tail = [str(i*100+k if i else 0) for k in range(len(prefix),len(spec["header"]))]
            rows.append("\t".join(prefix+tail)+"\n")
        body = (plain+"".join(rows)).encode()
        # Artificial sizes and gzip bytes get their own commitments in the test only.
        if site=="Tohoku":
            body = gzip.compress(body,mtime=0)
            spec["ranges"][0]["consumed_sha256"] = c.digest(body[:99])
        spec["size"] = len(body)
        bodies[site] = body
    return bodies


def rehearse(monkeypatch):
    specs = c.specification()
    ref = sample_ref(10003)
    bodies = fixture(specs,ref)
    responses = {v["url"]:Transfer(bodies[k],v) for k,v in specs.items()}
    monkeypatch.setattr(c,"build_opener",lambda *_:Offline(responses))
    monkeypatch.setattr(c,"specification",lambda:deepcopy(specs))
    monkeypatch.setattr(c.roster,"reference",lambda:ref)
    acquired = {name:c.fetch(name) for name in specs}
    assert acquired==bodies
    packets = c.read(acquired)
    assert set(packets)==set(c.REPS)
    for panel,r in c.REPS.items():
        packet = packets[panel]
        assert set(packet)=={"common","raw"}
        common,raw = packet["common"],packet["raw"]
        assert common.dtype==np.int64 and np.array_equal(common,np.arange(10003))
        assert raw.shape==(10003,2,2,r) and raw.dtype==np.float64 and not raw[0].any()
        source = specs["Tohoku" if panel=="Tohoku" else "Curitiba"]
        expect = common[1:,None]*100+np.array(source["columns"][panel])
        assert np.array_equal(raw[1:].reshape(-1,r*4),expect)
    a,b = packets["Curitiba"]["raw"],packets["CuritibaO"]["raw"]
    assert not np.shares_memory(a,b) and np.array_equal(a[:,0],b[:,0])
    return packets


def test_end_to_end(monkeypatch):
    rehearse(monkeypatch)


@pytest.mark.parametrize("corrupt",["header","nul","width","token","trailer","crc","second","prefix","size"])
def test_bad_bodies(corrupt):
    site = "Tohoku"
    specs,ref = c.specification(),sample_ref()
    body = fixture(specs,ref)[site]
    meta = specs[site]
    plain = gzip.decompress(body)
    if corrupt=="header": plain = b"x"+plain[1:]
    if corrupt=="nul": plain = plain[:-1]+b"\x00\n"
    if corrupt=="width": plain = plain[:-1]+b"\t1\n"
    if corrupt=="token": plain = plain[:-1]+b".0\n"
    body = gzip.compress(plain,mtime=0)
    if corrupt=="crc": body = body[:-8]+bytes(8)
    if corrupt=="second": body += gzip.compress(b"another")
    if corrupt=="trailer": body += b"A"
    meta["ranges"][0]["consumed_sha256"] = c.digest(body[:99]) if corrupt!="prefix" else "0"*64
    meta["size"] = len(body)+(corrupt=="size")
    with pytest.raises(ValueError):
        c.parse(site,c.decode(site,body,meta),meta,ref)


def test_coverage_fails_closed():
    ref = sample_ref(10000)
    axis = {i:i for i in range(len(ref.genes))}
    with pytest.raises(ValueError):
        c.shared(axis,{i:i for i in range(9999)},ref)
    ref.chromosome = ("1",)*10000
    with pytest.raises(ValueError):
        c.shared(axis,axis,ref)

def test_opaque_exclusions_and_validity_on_unknown_genes():
    specs,ref = c.specification(),sample_ref()
    table = fixture(specs,ref)["Curitiba"]
    spec = specs["Curitiba"]
    lines = table.decode().splitlines()
    fields = lines[1].split("\t")
    column = next(row["column"] for row in spec["slots"] if row["use"]=="excluded")
    fields[column] = "opaque"
    updated = (lines[0]+"\n"+"\t".join(fields)+"\n").encode()
    mapped,_ = c.parse("Curitiba",updated,spec,ref)
    assert mapped=={4:0}
    fields[0] = "unknown"
    fields[spec["columns"]["CuritibaO"][-1]] = "9.5"
    with pytest.raises(ValueError):
        c.parse("Curitiba",(lines[0]+"\n"+"\t".join(fields)+"\n").encode(),spec,ref)


def test_wrong_registered_sizes_and_prefixes():
    for site,spec in c.specification().items():
        with pytest.raises(ValueError,match="physical size"):
            c.decode(site,bytes(spec["size"]-1),spec)
        with pytest.raises(ValueError,match="prefix"):
            c.decode(site,bytes(spec["size"]),spec)


@pytest.mark.skipif(not c.serum.HGNC.is_file(),reason="Requires the signed public reference catalog")
def test_pinned_crosswalk_supports_gate():
    # This checks only HGNC and the atlas. It is not a measurement of assay coverage.
    ref = c.roster.reference()
    assert len(ref.genes)==19301
    index = c.shared({i:0 for i in ref.entrez.values()},{i:0 for i in ref.stable.values()},ref)
    assert np.all(np.diff(index)>0)
