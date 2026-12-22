"""Study 790. Only manufactured byte streams and public technical metadata."""
from email.message import Message
import gzip
from hashlib import sha256
from types import SimpleNamespace
import zlib

import pytest

from scripts import systems_redistribution_design as design


COLUMNS = ["gene_id"]+[f"GSM{i+6000000}" for i in range(12)]
LINE = ("\t".join(COLUMNS)+"\n").encode()


def response():
    body = gzip.compress(LINE+b"never decode\n")
    headers = Message()
    headers["Content-Length"] = "16384"
    headers["Content-Range"] = "bytes 0-16383/50000"
    headers["Last-Modified"] = "today"
    return SimpleNamespace(headers=headers,status=206,url="https://example.com/fixture",
                           read=lambda n:(body+bytes(16384))[:n])


def test_stop_after_first_lf(monkeypatch):
    make = zlib.decompressobj
    produced = bytearray()
    class Count:
        def __init__(self,*args):
            self.reader = make(*args)
        def decompress(self,source,limit):
            assert limit==1 and b"\n" not in produced
            block = self.reader.decompress(source,limit)
            produced.extend(block)
            return block
        @property
        def unconsumed_tail(self):
            return self.reader.unconsumed_tail
    monkeypatch.setattr(zlib,"decompressobj",Count)
    msg = response()
    info = design.inspect_prefix(msg,msg.url)
    assert produced==LINE and info["header"]==COLUMNS and info["size"]==50000
    assert info["delimiter"]=="\t" and info["header_sha256"]==sha256(LINE).hexdigest()


@pytest.mark.parametrize("case",["redirect","status","no_range","whole","extra","missing",
                                  "wrong_start","encoding","location","duplicate","modified"])
def test_before_read(case):
    msg = response()
    fields = msg.headers
    if case=="redirect":
        msg.url += "?else"
    if case=="status":
        msg.status = 200
    if case=="no_range":
        del fields["Content-Range"]
    if case=="whole":
        fields.replace_header("Content-Range","bytes 0-16383/16384")
    if case=="extra":
        fields.replace_header("Content-Range","bytes 0-16384/50000")
    if case=="missing":
        del fields["Content-Length"]
    if case=="wrong_start":
        fields.replace_header("Content-Range","bytes 1-16384/50000")
    if case=="encoding":
        fields["Content-Encoding"] = "gzip"
    if case=="location":
        fields["Location"] = "https://example.com"
    if case=="duplicate":
        fields["Content-Length"] = "16384"
    if case=="modified":
        del fields["Last-Modified"]
    msg.read = lambda n:pytest.fail("Invalid response consumed")
    with pytest.raises(ValueError):
        design.inspect_prefix(msg,"https://example.com/fixture")


@pytest.mark.parametrize("bad",[b"",LINE,b"\x1f\x8b",gzip.compress(b"not a header\n"+LINE),
                                gzip.compress(LINE[:-1]),gzip.compress(b"x"*4096+LINE),
                                gzip.compress(b"\x00"+LINE),gzip.compress(b"\xff"+LINE),
                                gzip.compress(b"\t".join([b"13"]*42)+b"\n"),
                                gzip.compress(b"# prefix\n"+LINE)])
def test_bad_stream_or_nonheader(bad):
    with pytest.raises(ValueError):
        design.header(bad)


def test_limited_read():
    msg = response()
    msg.read = lambda n:b""
    with pytest.raises(ValueError):
        design.inspect_prefix(msg,msg.url)


def test_sequences_require_unique_human_specimens():
    run = dict(experiment_accession="SRX1",sample_accession="SAMN1",run_accession="SRR1",
               library_name="GSM1",study_accession="PRJNA1",sample_title="t1",tax_id="9606",
               scientific_name="Homo sapiens")
    row = dict(id="GSM1",Sample_title=["t1"],Sample_organism_ch1=["Homo sapiens"],
               Sample_relation=["BioSample: SAMN1","SRA: SRX1"])
    assert design.match_runs([run],[row],"PRJNA1")=={"GSM1":run}
    for key in run:
        with pytest.raises(ValueError):
            design.match_runs([dict(run,**{key:"other"})],[row],"PRJNA1")
    with pytest.raises(ValueError):
        design.match_runs([run,run],[row],"PRJNA1")
    with pytest.raises(ValueError):
        design.match_runs([run],[dict(row,Sample_organism_ch1=["other"])],"PRJNA1")


def test_exact_provenance():
    records = design.provenance(design.ROOT)
    assert set(records)=={"Colorado","Karolinska"}
    for site,packet in records.items():
        assert len(packet["selected"])==12
        assert len(packet["runs"])==(42 if site=="Colorado" else 24)
        assert len(set(s["biosample"] for s in packet["selected"]))==12
        for row in packet["selected"]:
            assert packet["runs"][row["id"]]["experiment_accession"]==row["experiment"]
            assert packet["runs"][row["id"]]["sample_accession"]==row["biosample"]
            assert packet["runs"][row["id"]]["sample_title"]==row["title"]
            assert packet["runs"][row["id"]]["tax_id"]=="9606"


def specimen():
    run = dict(experiment_accession="SRX31",run_accession="SRR12",sample_title="CM total")
    values = ["SRX31","SRR12","GSM4_r1","CM_V_IP1_S11_L003_R1_001.fastq.gz",
              "CM_V_IP1_S11_L003_R2_001.fastq.gz"]
    return {"GSM4":run},[dict(experiment="SRX31",values=values)]


def test_identify_original_names_by_paired_files():
    runs,records = specimen()
    assert design.original_names(runs,records)=={"GSM4":"CM_V_IP1"}


@pytest.mark.parametrize("change",["experiment","run","alias","channel","opposite","extra","missing","dup"])
def test_name_failures(change):
    runs,records = specimen()
    vals = records[0]["values"]
    if change=="experiment":
        records[0]["experiment"] = "SRX32"
    elif change=="run":
        vals[1] = "SRR8"
    elif change=="alias":
        vals[2] = "GSM5_r1"
    elif change=="channel":
        vals[-1] = vals[-2]
    elif change=="opposite":
        vals[-1] = vals[-1].replace("IP","")
    elif change=="extra":
        vals.append("new.fastq.gz")
    elif change=="missing":
        vals.pop()
    elif change=="dup":
        records *= 2
    with pytest.raises(ValueError):
        design.original_names(runs,records)


def test_columns_do_not_use_order_or_subset():
    header = ["geneID","second","other","first"]
    mapping = {"A":"first","B":"second","C":"other"}
    assert design.columns(header,["geneID"],mapping)=={"A":3,"B":1,"C":2}
    for bad in (header[:2]+header[3:],header+["new"],["ID"]+header[1:],
                header[:2]+["second","first"],header[:2]+["unknown","first"]):
        with pytest.raises(ValueError):
            design.columns(bad,["geneID"],mapping)
    with pytest.raises(ValueError):
        design.columns(header,["geneID"],dict(mapping,D="other"))


def test_checked_enrollment():
    report = design.issue(design.ROOT)
    assert report["study"]==790 and report["column_base"]==0
    expected = {"Colorado":[23,24,25,20,21,22,17,18,19,14,15,16],
                "Karolinska":[1,3,5,2,4,6,7,9,11,8,10,12]}
    for site,packet in report["sites"].items():
        assert packet["status"]=="ready" and packet["units"]=="counts"
        assert len(packet["files"])==1 and len(packet["samples"])==12
        picks = sorted(packet["samples"],key=lambda s:(s["arm"],s["fraction"],s["rep"]))
        assert [s["column"] for s in picks]==expected[site]
        for s in picks:
            source = packet["files"][s["file"]]
            assert source["header"][s["column"]]==s["label"]
            assert s["gsm"] in packet["all_columns"]
            assert packet["all_columns"][s["gsm"]]==s["column"]
        assert len(packet["all_columns"])==(42 if site=="Colorado" else 24)
