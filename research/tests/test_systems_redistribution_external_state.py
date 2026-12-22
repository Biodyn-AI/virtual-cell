"""Study 814. Artificial annotated TSV and XML cells in the registered physical columns."""
import gzip
import io
import json
import zipfile

import numpy as np
import pytest

from scripts import systems_oxygen_roster as roster
from scripts import systems_redistribution_external_drug as drug
from scripts import systems_redistribution_external_state as state
from scripts import systems_serum_roster as serum


COLS = {"Brown":list(range(1,13)),"Leuven":[16,17,18,1,2,3,25,26,27,10,11,12]}
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")+["AA","AB","AC","AD","AE"]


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


def source(site):
    [spec]=[s for s in state.specification().values() if s["site"]==site]
    assert list(spec["slots"])==COLS[site]
    return spec


def brown(keys=("oldB","NM_001.2","103","104","mixed"),bad=None):
    line="\t".join(source("Brown")["header"])+"\r\n"
    for j,key in enumerate(keys):
        fields=[key]+[str(j*100+i) for i in range(12)]+["irrelevant"]
        if bad is not None and j==len(keys)-1:
            fields[-2]=bad
        line+="\t".join(fields)+"\r\n"
    return gzip.compress(line.encode(),mtime=0)


def leuven(mode="ok",bad=None,keys=(2,1,3,4,5)):
    spec=source("Leuven")
    labels=[s for s in spec["header"] if s is not None]
    ids=[f"ENSG{key:011d}.2" if isinstance(key,int) else key for key in keys]
    if mode=="label":
        labels[1]="wrong"
    strings="<sst>"+"".join("<si><t>"+v+"</t></si>" for v in labels+ids)+"</sst>"
    cells=[f'<c r="{letter}1" t="s"><v>{v}</v></c>' for letter,v in zip(LETTERS,spec["shared_ids"],strict=True)]
    if mode=="index":
        cells[14]=cells[14].replace("57530","29")
    rows=['<row r="1">'+"".join(cells)+"</row>"]
    for j,_ in enumerate(keys):
        n=j+2
        cells=[f'<c r="A{n}" t="s"><v>{j+30}</v></c>']
        for pos,letter in enumerate(LETTERS[1:],1):
            if pos not in COLS["Leuven"]:
                cells.append(f'<c r="{letter}{n}" t="e"><v>EXCLUDED</v></c>')
                continue
            value=str(100*j+COLS["Leuven"].index(pos))
            if bad is not None and j==len(keys)-1:
                value=bad
            cells.append(f'<c r="{letter}{n}"><v>{value}</v></c>')
        if mode=="duplicate":
            cells.append(cells[1])
        if mode=="wrong_row":
            cells[1]=cells[1].replace(f"B{n}","B99")
        if mode=="missing":
            cells.pop(1)
        if mode=="formula":
            cells[1]=cells[1].replace("<v>","<f>1</f><v>")
        if mode=="boolean":
            cells[1]=cells[1].replace("<c ",'<c t="b" ')
        if mode=="bad_key":
            cells[0]=cells[0].replace('t="s"','t="n"')
        if mode=="dangling":
            cells[0]=cells[0].replace(f">{j+30}<",">11111<")
        rows.append(f'<row r="{n}">'+"".join(cells)+"</row>")
    sheet='<worksheet xmlns="http://example.test"><sheetData>'+"".join(rows)+"</sheetData></worksheet>"
    if mode=="doctype":
        sheet="<!DOCTYPE worksheet>"+sheet
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as book:
        book.writestr("xl/worksheets/sheet1.xml",sheet)
        book.writestr("xl/sharedStrings.xml",strings)
        if mode=="extra":
            book.writestr("xl/worksheets/sheet2.xml","unexpected")
        if mode=="path":
            book.writestr("../escaped","unexpected")
    return out.getvalue()


def packets(fixture):
    return {site:state.parse_table(body,source(site),*fixture)
            for site,body in zip(COLS,(brown(),leuven()),strict=True)}


def test_complete_packets(fixture):
    assert state.SITES==tuple(COLS)
    for packet in packets(fixture).values():
        expected=np.arange(12)[None,:]+100*np.array([1,0,2])[:,None]
        assert packet["values"].shape==(4,2,2,3)
        np.testing.assert_array_equal(packet["values"][:3],expected.reshape(3,2,2,3))
        assert np.isnan(packet["values"][3]).all() and packet["diagnostics"]["complete"]==3


@pytest.mark.parametrize("key",["Alpha","oldAlpha","NM_002","101","uc001aaa.4","ENSG00000000001.1"])
def test_brown_unique_or_repeated(fixture,key):
    spec=source("Brown")
    assert state.parse_table(brown([key]),spec,*fixture)["diagnostics"]["complete"]==1
    assert state.parse_table(brown(["NM_001",key]),spec,*fixture)["diagnostics"]["complete"]==0


def test_leuven_stable_ids_only(fixture):
    packet=state.parse_table(leuven(keys=[1,1,"Beta","103","NM_001","unregistered"]),source("Leuven"),*fixture)
    assert np.isnan(packet["values"]).all()


@pytest.mark.parametrize("bad",["","0.1","-1","NaN","Inf"," 1","1.0000000000000000001","9007199254740992","1e-500"])
def test_all_selected_fields_checked_including_unmapped(fixture,bad):
    for site,raw in zip(COLS,(brown(bad=bad),leuven(bad=bad)),strict=True):
        with pytest.raises(ValueError):
            state.parse_table(raw,source(site),*fixture)


@pytest.mark.parametrize("mode",["label","index","duplicate","wrong_row","missing","formula","boolean",
                                 "bad_key","dangling","doctype","extra","path"])
def test_bad_workbook(fixture,mode):
    with pytest.raises(ValueError):
        state.parse_table(leuven(mode),source("Leuven"),*fixture)


def test_tsv_structure(fixture):
    body=brown()
    text=gzip.decompress(body)
    for bad in [body+body,body+b"\x00",body[:-1],gzip.compress(b"X"+text),gzip.compress(text.replace(b"\r\n",b"\n")),
                gzip.compress(text+b"extra"),gzip.compress(text+b"\x00"),gzip.compress(text+b"\xff"),brown(("0","1")),
                brown(("1","2"))]:
        with pytest.raises(ValueError):
            state.parse_table(bad,source("Brown"),*fixture)


def test_physical_pins():
    for site,raw in zip(COLS,(brown(),leuven()),strict=True):
        spec=source(site)
        with pytest.raises(ValueError):
            state.authenticate(raw,spec,synthetic=False)
        note=dict(offset=0,length=5,sha256=state.byte_digest(raw[:5]))
        test=dict(spec,size=len(raw),ranges=[note],string_ranges=[])
        assert state.authenticate(raw,test,synthetic=False)["size"]==len(raw)
        with pytest.raises(ValueError):
            state.authenticate(b"wrong"+raw[5:],test,synthetic=False)


@pytest.mark.parametrize("bad",["none","rep","sites","negative","partial","axis","count","chromosome"])
def test_common_coverage_and_serialization(tmp_path,fixture,monkeypatch,bad):
    ref,_=fixture
    monkeypatch.setattr(state,"MIN_GENES",3)
    monkeypatch.setattr(state,"MIN_CHROMOSOMES",3)
    panels=packets(fixture)
    values=panels["Brown"]["values"]
    if bad=="rep":
        panels["Brown"]["values"]=values[:,:,:,:1]
    if bad=="sites":
        panels.pop("Leuven")
    if bad=="negative":
        values[0]=-1
    if bad=="partial":
        values[0,0,1,1]=np.nan
    if bad=="axis":
        panels["Brown"]["genes"]=np.roll(ref.genes,1)
    if bad=="count":
        values[0]=np.nan
    if bad=="chromosome":
        ref.chromosome=("1",)*4
    if bad!="none":
        with pytest.raises(ValueError):
            state.common_axis(panels,ref)
        return
    values[0]=0
    (tmp_path/"private").mkdir()
    pins={"814":"a"*64,"812":"b"*64,"813":"c"*64}
    pin=state.issue(tmp_path,panels,ref,pins,synthetic=True)
    release=tmp_path/"issued"
    report=json.loads((release/"issued.json").read_bytes())
    assert pin==state.digest(release/"issued.json") and report["code"]==state.stamp()
    assert report["design"]==state.DESIGN and report["study"]==814 and report["synthetic"]
    assert report["lock"]==pins["814"] and report["locks"]=={"812":"b"*64,"813":"c"*64}
    assert sorted(report["files"])==["Brown.npz","Leuven.npz"]
    assert "private" not in repr(report) and "diagnostics" not in repr(report)
    for site,packet in panels.items():
        path=release/(site+".npz")
        assert state.digest(path)==report["files"][path.name]
        with np.load(path,allow_pickle=False) as saved:
            assert set(saved)=={"common","raw"}
            np.testing.assert_array_equal(saved["common"],[0,1,2])
            np.testing.assert_array_equal(saved["raw"],packet["values"][:3])
    with pytest.raises((ValueError,FileExistsError)):
        state.issue(tmp_path,panels,ref,pins,synthetic=True)


def test_missing_or_changed_freeze_and_permission(tmp_path,monkeypatch):
    pins = {}
    for study,tag in (("814","state"),("812","predictions"),("813","assessment")):
        folder = tmp_path/("2026-12-18-systems-redistribution-external-"+tag)
        folder.mkdir()
        manifest = folder/"frozen.sha256"
        if study=="814":
            root = folder
            monkeypatch.setattr(state,"ROOT",root)
            (root/"plan.md").write_bytes((state.REPO/state.CODE[0]).read_bytes())
            with manifest.open("x") as stream:
                print(state.PLAN,"plan.md",sep="  ",file=stream)
                for key,pin in state.stamp().items():
                    source = root/"repo"/key
                    source.parent.mkdir(parents=True,exist_ok=True)
                    source.write_bytes((state.REPO/key).read_bytes())
                    print(pin,"repo/"+key,sep="  ",file=stream)
        else:
            manifest.write_text("synthetic "+study)
        pins[study] = state.digest(manifest)
    monkeypatch.setattr(state,"build_opener",lambda *a:pytest.fail("Network client started"))
    assert state.preflight(pins)==state.specification()
    with pytest.raises(ValueError):
        state.release(pins)
    for study in pins:
        with pytest.raises(ValueError):
            state.release(dict(pins,**{study:"f"*64}),authorized=True)
    with pytest.raises(ValueError):
        state.release({"814":pins["814"]},authorized=True)
    (root/"plan.md").write_text("wrong")
    with pytest.raises(ValueError):
        state.release(pins,authorized=True)
