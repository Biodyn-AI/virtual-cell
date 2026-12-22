"""Study 796. No observation or network access."""
from email.message import Message
from types import SimpleNamespace
import json

import numpy as np
import pytest

from scripts import systems_redistribution_acquisition as acquisition


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(acquisition,"MIN_GENES",16)
    monkeypatch.setattr(acquisition,"MIN_CHROMOSOMES",6)
    ref = SimpleNamespace(genes=tuple("g"+str(i) for i in range(24)),chromosome=tuple("12345678"*3))
    packets = {}
    for j,site in enumerate(acquisition.SITES):
        values = np.arange(24*12,dtype=float).reshape(24,2,2,3)+1000*j
        values[j+1] = np.nan
        values[0] = 0.
        packets[site] = dict(genes=np.array(ref.genes),values=values,diagnostics={"private":True})
    return ref,packets


def test_common_is_complete_in_both_and_ordered(toy):
    ref,packets = toy
    expected = [0,*range(3,24)]
    index = acquisition.common_axis(packets,ref)
    assert index.dtype==np.int64
    np.testing.assert_array_equal(index,expected)
    for packet in packets.values():
        packet["values"] *= 0.
    np.testing.assert_array_equal(acquisition.common_axis(packets,ref),expected)


@pytest.mark.parametrize("case",["missing","extra","unknown","shift","duplicate","truncated","partial",
                                  "negative","inf","fraction","huge","gene_limit","chromosome_limit"])
def test_failed_alignment(toy,case):
    ref,packets = toy
    packet = packets["Colorado"]
    if case=="missing":
        packets.pop("Karolinska")
    if case=="extra":
        packets["unknown"] = packet
    if case=="unknown":
        packet["genes"][3] = "x"
    if case=="shift":
        packet["genes"] = np.roll(packet["genes"],1)
    if case=="duplicate":
        packet["genes"][0] = packet["genes"][1]
    if case=="truncated":
        packet["values"] = packet["values"][:,:,:,:2]
    values = {"partial":np.nan,"negative":-1.,"inf":np.inf,"fraction":.5,"huge":float(2**53)}
    if case in values:
        packet["values"][2,0,0,0] = values[case]
    if case=="gene_limit":
        packet["values"][:10] = np.nan
    if case=="chromosome_limit":
        ref.chromosome = tuple("1234"*6)
    with pytest.raises(ValueError):
        acquisition.common_axis(packets,ref)


def test_pinned_design_and_reference():
    assert acquisition.SITES==("Colorado","Karolinska")
    assert acquisition.MIN_GENES==10000 and acquisition.MIN_CHROMOSOMES==20
    code = acquisition.stamp()
    assert code["docs/repeat_systems_redistribution_acquisition_plan.md"]==acquisition.PLAN
    assert code["scripts/systems_redistribution_reader.py"]==acquisition.READER
    assert code["results/systems_redistribution_design_issued.json"]==acquisition.DESIGN


@pytest.mark.parametrize("case",["ok","redirect","partial","range","wrong_size","truncated",
                                  "trailing","encoded","changed","repeat","renamed","chunked"])
def test_transport(case):
    url = "https://example.com/exact.gz"
    fields = Message()
    fields["Last-Modified"] = "today"
    fields["Content-Length"] = "5"
    msg = SimpleNamespace(status=200,url=url,headers=fields,read=lambda n:b"12345")
    if case=="redirect":
        msg.url += "?else"
    if case=="partial":
        msg.status = 206
    if case=="range":
        fields["Content-Range"] = "bytes 0-4/5"
    if case=="wrong_size":
        fields.replace_header("Content-Length","4")
    if case in ("truncated","trailing"):
        msg.read = lambda n:b"1234" if case=="truncated" else b"123456"
    if case=="encoded":
        fields["Content-Encoding"] = "gzip"
    if case=="chunked":
        fields["Transfer-Encoding"] = "chunked"
    if case=="changed":
        fields.replace_header("Last-Modified","yesterday")
    if case=="repeat":
        fields["Content-Length"] = "5"
    if case=="renamed":
        fields["Content-Disposition"] = "attachment; filename=other.gz"
    meta = dict(size=5,modified="today")
    if case=="ok":
        assert acquisition.transfer(msg,url,meta)==b"12345"
    else:
        with pytest.raises(ValueError):
            acquisition.transfer(msg,url,meta)


def test_gate_rejects_changed_plan_or_lock_before_network(tmp_path,monkeypatch):
    pins = {}
    for study,tag in (("796","acquisition"),("797","forecast"),("798","assessment")):
        folder = tmp_path/("2026-12-18-systems-redistribution-"+tag)
        folder.mkdir()
        manifest = folder/"frozen.sha256"
        if study=="796":
            root = folder
            monkeypatch.setattr(acquisition,"ROOT",root)
            (root/"plan.md").write_bytes((acquisition.REPO/acquisition.CODE[0]).read_bytes())
            with manifest.open("x") as stream:
                print(acquisition.PLAN,"plan.md",sep="  ",file=stream)
                for key,pin in acquisition.stamp().items():
                    source = root/"repo"/key
                    source.parent.mkdir(parents=True,exist_ok=True)
                    source.write_bytes((acquisition.REPO/key).read_bytes())
                    print(pin,"repo/"+key,sep="  ",file=stream)
        else:
            manifest.write_text("synthetic "+study)
        pins[study] = acquisition.digest(manifest)
    monkeypatch.setattr(acquisition,"build_opener",lambda *a:pytest.fail("Network client started"))
    assert set(acquisition.preflight(pins))==set(acquisition.SITES)
    for study in pins:
        with pytest.raises(ValueError):
            acquisition.release(dict(pins,**{study:"f"*64}))
    with pytest.raises(ValueError):
        acquisition.release({"796":pins["796"]})
    (root/"plan.md").write_text("wrong")
    with pytest.raises(ValueError):
        acquisition.release(pins)


def test_release_packet_contains_no_diagnostics(tmp_path,toy):
    ref,packets = toy
    private = tmp_path/"private"
    private.mkdir()
    pins = {"796":"a"*64,"797":"b"*64,"798":"c"*64}
    pin = acquisition.issue(tmp_path,packets,ref,pins,synthetic=True)
    release = tmp_path/"issued"
    report = json.loads((release/"issued.json").read_bytes())
    assert pin==acquisition.digest(release/"issued.json")
    assert report["study"]==796 and report["code"]==acquisition.stamp()
    assert report["synthetic"] and report["plan"]==acquisition.PLAN
    assert report["lock"]==pins["796"] and report["locks"]=={"797":"b"*64,"798":"c"*64}
    assert sorted(report["files"])==["Colorado.npz","Karolinska.npz"]
    assert "private" not in repr(report) and "private" in (private/"diagnostics.json").read_text()
    for site,packet in packets.items():
        path = release/(site+".npz")
        assert acquisition.digest(path)==report["files"][path.name]
        with np.load(path) as saved:
            assert set(saved)=={"common","raw"}
            np.testing.assert_array_equal(saved["common"],[0,*range(3,24)])
            np.testing.assert_array_equal(saved["raw"],packet["values"][saved["common"]])
    with pytest.raises((ValueError,FileExistsError)):
        acquisition.issue(tmp_path,packets,ref,pins,synthetic=True)
