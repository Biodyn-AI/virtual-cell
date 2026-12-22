"""Study 811. Only manufactured assay bytes and isolated identity dictionaries."""
import gzip
import json

import numpy as np
import pytest

from scripts import systems_redistribution_external_drug as drug
from scripts import systems_serum_roster as serum
from scripts import systems_oxygen_roster as roster


COLS = {"NYU":[11,12,9,10,7,8,5,6],"MontrealC":[30,32,34,31,33,35,36,38,40,37,39,41],
        "MontrealD":[42,44,46,43,45,47,48,50,52,49,51,53]}


@pytest.fixture
def fixture():
    genes = ("Alpha","Beta","Gamma","Odd")
    rows = [dict(symbol=g,hgnc_id=f"HGNC:{i}",status="Approved",ensembl_gene_id=f"ENSG{i:011d}",
                 entrez_id=str(100+i),prev_symbol="",alias_symbol="",ucsc_id="",refseq_accession="")
            for i,g in enumerate((*genes,"NC"),1)]
    rows[0].update(prev_symbol="oldAlpha",ucsc_id="uc001aaa.2",refseq_accession="NM_001|NM_002.2")
    rows[1].update(alias_symbol="oldB|mixed",ucsc_id="uc001bbb.1",refseq_accession="NM_003")
    rows[2].update(alias_symbol="oldG")
    rows[-1].update(alias_symbol="mixed",ucsc_id="uc001bbb.2",refseq_accession="NM_003.8")
    base = serum.catalog(genes,[r["hgnc_id"] for r in rows[:4]],[r["ensembl_gene_id"] for r in rows[:4]],
                         ("1","2","X","contig"),rows)
    ref = roster.catalog(base,rows)
    return ref,drug.aliases(ref,rows)


@pytest.mark.parametrize("key,label,owner",[
    ("ENSG00000000001.1","Alpha",0),("101","oldAlpha",0),("oldAlpha","-",0),("oldB","Beta",1),
    ("uc001aaa.7","Alpha",0),("NM_001.6","Alpha",0),("NM_002","",0),("uc999zzz.1","oldG",2),
    ("uc001bbb.2","Beta",None),("NM_003","Beta",None),("uc999zzz.3","mixed",None),
    ("mixed","Beta",None),("unknown","Alpha",None),("uc001aaa.5","Beta",None),("","Alpha",None),
    ("Gamma","alien",None),("alpha","Alpha",None),("104","Odd",None),("NM_001;Beta","Alpha",None)])
def test_unique_and_concordant(fixture,key,label,owner):
    mapped,diag = drug.nyu_match([key],[label],*fixture)
    assert mapped==({} if owner is None else {owner:0})
    assert sum(diag["rejected"].values())+len(mapped)==1


@pytest.mark.parametrize("other",["oldAlpha","uc001aaa.5","101","101.0","NM_002;wrong","Alpha","ENSG00000000001.2"])
def test_no_duplicate_or_aggregate(fixture,other):
    assert drug.nyu_match(["NM_001",other],["Alpha","-"],*fixture)[0]=={}
    assert drug.nyu_match(["uc999zzz.2","uc999zzz.3"],["Alpha","Beta"],*fixture)[0]=={}


def manufacture(spec,keys=("Beta","Alpha","Gamma","Odd","missing")):
    table = bytearray(drug.reader.header_line(spec))
    for j,key in enumerate(keys):
        fields = ["opaque"]*len(spec["header"])
        fields[0] = key
        if "NYU" in spec["slots"]:
            fields[-1] = key
        for site in spec["slots"]:
            for index,col in enumerate(COLS[site]):
                fields[col] = str(100*j+index+1000*list(COLS).index(site))
        table.extend(("\t".join(fields)+"\n").encode())
    return bytes(table)


def test_all_slots_and_exclusions(fixture):
    assert drug.SITES==tuple(COLS)
    specs = drug.specification()
    assert len(specs)==2
    for url,spec in specs.items():
        assert url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/series/")
        raw = manufacture(spec)
        packets = drug.parse_table(raw,spec,*fixture)
        for site,packet in packets.items():
            n = drug.REPS[site]
            assert list(spec["slots"][site])==COLS[site]
            order = np.array([1,0,2])[:,None]
            want = order*100+1000*list(COLS).index(site)+np.arange(4*n)
            assert packet["values"].shape==(4,2,2,n)
            np.testing.assert_array_equal(packet["values"][:3],want.reshape(3,2,2,n))
            assert np.isnan(packet["values"][3]).all()
            assert packet["diagnostics"]["complete"]==3


@pytest.mark.parametrize("bad",["","0.1","-1","NaN","Inf"," 1","1.0000000000000000001","9007199254740992","1e-500"])
def test_all_selected_fields_checked_including_unmapped(fixture,bad):
    for spec in drug.specification().values():
        table = manufacture(spec).splitlines()
        for site in spec["slots"]:
            row = table[-1].split(b"\t")
            row[COLS[site][-1]] = bad.encode()
            with pytest.raises(ValueError):
                drug.parse_table(b"\n".join(table[:-1]+[b"\t".join(row)]),spec,*fixture)


def test_authentication_and_structure(fixture):
    for spec in drug.specification().values():
        raw = manufacture(spec)
        body = gzip.compress(raw)
        with pytest.raises(ValueError):
            drug.authenticate(body,spec)
        assert drug.authenticate(body,dict(spec,size=len(body)))["size"]==len(body)
        for bad in [body+body,body+b"\x00",body[:-1],gzip.compress(b"X"+raw)]:
            with pytest.raises(ValueError):
                drug.authenticate(bad,dict(spec,size=len(bad)))
        for bad in [raw.rstrip()+b"\tmore",raw+b"\x00\n",raw+b"\xff",manufacture(spec,("0","1")),
                    manufacture(spec,("1","2"))]:
            with pytest.raises(ValueError):
                drug.parse_table(bad,spec,*fixture)


@pytest.mark.parametrize("bad",["none","rep","sites","negative","partial","axis","count","chromosome"])
def test_common_coverage_and_serialization(tmp_path,fixture,monkeypatch,bad):
    ref,_ = fixture
    monkeypatch.setattr(drug,"MIN_GENES",3)
    monkeypatch.setattr(drug,"MIN_CHROMOSOMES",3)
    packets = {}
    for spec in drug.specification().values():
        packets.update(drug.parse_table(manufacture(spec),spec,*fixture))
    values = packets["NYU"]["values"]
    if bad=="rep":
        packets["NYU"]["values"] = values[:,:,:,:1]
    if bad=="sites":
        packets.pop("MontrealD")
    if bad=="negative":
        values[0] = -1
    if bad=="partial":
        values[0,0,1,1] = np.nan
    if bad=="axis":
        packets["NYU"]["genes"] = np.roll(ref.genes,1)
    if bad=="count":
        values[0] = np.nan
    if bad=="chromosome":
        ref.chromosome = ("1",)*4
    if bad!="none":
        with pytest.raises(ValueError):
            drug.common_axis(packets,ref)
        return
    values[0] = 0
    (tmp_path/"private").mkdir()
    pins = {"811":"a"*64,"812":"b"*64,"813":"c"*64}
    pin = drug.issue(tmp_path,packets,ref,pins,synthetic=True)
    release = tmp_path/"issued"
    report = json.loads((release/"issued.json").read_bytes())
    assert pin==drug.digest(release/"issued.json") and report["code"]==drug.stamp()
    assert report["design"]==drug.DESIGN and report["study"]==811 and report["synthetic"]
    assert report["lock"]==pins["811"] and report["locks"]=={"812":"b"*64,"813":"c"*64}
    assert sorted(report["files"])==["MontrealC.npz","MontrealD.npz","NYU.npz"]
    assert "private" not in repr(report) and "diagnostics" not in repr(report)
    for site,packet in packets.items():
        path = release/(site+".npz")
        assert drug.digest(path)==report["files"][path.name]
        with np.load(path,allow_pickle=False) as saved:
            assert set(saved)=={"common","raw"}
            np.testing.assert_array_equal(saved["common"],[0,1,2])
            np.testing.assert_array_equal(saved["raw"],packet["values"][:3])
    with pytest.raises((ValueError,FileExistsError)):
        drug.issue(tmp_path,packets,ref,pins,synthetic=True)


def test_missing_or_changed_freeze_and_permission(tmp_path,monkeypatch):
    pins = {}
    for study,tag in (("811","drug"),("812","predictions"),("813","assessment")):
        folder = tmp_path/("2026-12-18-systems-redistribution-external-"+tag)
        folder.mkdir()
        manifest = folder/"frozen.sha256"
        if study=="811":
            root = folder
            monkeypatch.setattr(drug,"ROOT",root)
            (root/"plan.md").write_bytes((drug.REPO/drug.CODE[0]).read_bytes())
            with manifest.open("x") as stream:
                print(drug.PLAN,"plan.md",sep="  ",file=stream)
                for key,pin in drug.stamp().items():
                    source = root/"repo"/key
                    source.parent.mkdir(parents=True,exist_ok=True)
                    source.write_bytes((drug.REPO/key).read_bytes())
                    print(pin,"repo/"+key,sep="  ",file=stream)
        else:
            manifest.write_text("synthetic "+study)
        pins[study] = drug.digest(manifest)
    monkeypatch.setattr(drug,"build_opener",lambda *a:pytest.fail("Network client started"))
    assert drug.preflight(pins)==drug.specification()
    with pytest.raises(ValueError):
        drug.release(pins)
    for study in pins:
        with pytest.raises(ValueError):
            drug.release(dict(pins,**{study:"f"*64}),authorized=True)
    with pytest.raises(ValueError):
        drug.release({"811":pins["811"]},authorized=True)
    (root/"plan.md").write_text("wrong")
    with pytest.raises(ValueError):
        drug.release(pins,authorized=True)
