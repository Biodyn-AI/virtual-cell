"""Study 782. Manufactured HaCaT tables and synthetic coding catalogues."""
import gzip

import numpy as np
import pytest

from scripts import systems_hacat_reader as reader
from scripts import systems_oxygen_roster as roster
from scripts import systems_serum_roster as serum


def stable(n):
    return f"ENSG{n:011d}"


@pytest.fixture
def ref():
    genes = ("Alpha","Beta","Gamma","Delta","Odd","Repeated","Entrez","Alt")
    rows = [dict(symbol=g,hgnc_id=f"HGNC:{i}",status="Approved",ensembl_gene_id=stable(i),
                 entrez_id=str(100+i),prev_symbol="",alias_symbol="")
            for i,g in enumerate((*genes,"NC1","NC2","NC3"),1)]
    rows[0].update(alias_symbol="A1|alias",prev_symbol="old")
    rows[2].update(alias_symbol="C1|alias")
    rows[8].update(ensembl_gene_id=stable(6),alias_symbol="Delta")
    rows[9].update(entrez_id="107")
    rows[-1].update(status="Entry Withdrawn",alias_symbol="Beta")
    base = serum.catalog(genes,[r["hgnc_id"] for r in rows[:8]],
                         [r["ensembl_gene_id"] for r in rows[:8]],
                         ("1","2","X","MT","contig","3","4","5"),rows)
    return roster.catalog(base,rows)


def test_primary_namespaces_and_conflicts(ref):
    ids = [stable(1)+".4","102","Gamma",stable(4),stable(5),stable(6),"107","unknown"]
    names = ["old","Beta","Gamma","Delta","Odd","Repeated","Entrez",""]
    chosen, counts = reader.match(ids,names,ref)
    assert chosen == {0:0,1:1,2:2,3:3}
    assert counts["input"] == 8 and counts["mapped"] == 4
    assert counts["rejected"] == {"chromosome":1, "unsupported_id":3}
    ids = ["Alpha","Beta","Gamma","Delta","Alt","old","alpha"]
    names = ["alias","A1","Alpha","Delta","not known","",""]
    chosen, counts = reader.match(ids,names,ref)
    assert not chosen and counts["rejected"] == {"unsupported_id":3,"name_conflict":4}
    chosen, _ = reader.match([stable(1),stable(3),"102"], ["A1","C1",""], ref)
    assert chosen == {0:0,1:2,2:1}


@pytest.mark.parametrize("other", [stable(1),stable(1)+".9",stable(1)+";bad",
                                    "Alpha","101","0101","101.0","Beta|101"])
def test_any_duplicate_claim_rejects_all_copies(ref,other):
    picked, stats = reader.match([stable(1)+".1",other,"Gamma"],["Alpha","conflict",""],ref)
    assert picked == {2:2}
    assert stats["rejected"]["repeated_id"] >= 1
    assert stats["input"] == stats["mapped"] + sum(stats["rejected"].values())


@pytest.mark.parametrize("ids,names", [([],[]),(["Alpha"],[]),(["Alpha"],[2]),([[1]],["a"]),
                                       (["Alpha"],np.array([["a"]])),([1],["a"])])
def test_mapping_accepts_only_original_string_vectors(ref,ids,names):
    with pytest.raises(ValueError):
        reader.match(ids,names,ref)


def test_secondary_entrez_checked_without_rescuing_primary(ref):
    ids = [stable(1),stable(2),stable(3),stable(4),"unknown","Alt"]
    chosen, counts = reader.match(ids,[""]*6,ref,["102","102","103.0","NA","101",""])
    assert chosen == {1:1,3:3,7:5}
    assert counts["rejected"] == {"unsupported_id":1,"entrez_conflict":2}
    with pytest.raises(ValueError):
        reader.match(ids,[""]*6,ref,["101"])


@pytest.fixture
def spec(monkeypatch,ref):
    spec = reader.specification()
    monkeypatch.setattr(reader,"specification",lambda:spec)
    monkeypatch.setattr(roster,"reference",lambda:ref)
    return spec


@pytest.fixture
def examples(spec):
    fake = {site:{} for site in spec}
    for site,sources in spec.items():
        for url,meta in sources.items():
            body = reader.header_line(meta)
            for i,name in enumerate(("Alpha","Beta"),1):
                fields = ["not a number"]*len(meta["header"])
                fields[0] = stable(i)+".3"
                if site=="Nanyang":
                    index = int(url.split("/")[-1][3:10])-6123353
                    fields[4] = "0" if i==1 else str((1+index)/4)
                    fields[5] = name
                    if i==1:
                        fields = fields[:6]
                else:
                    fields[1:3] = [str(100+i),name]
                    for value,column in enumerate((3,10,14,7,11,4),1):
                        fields[column] = "0" if i==1 else str(value)
                body += ("\t".join(fields)+"\n").encode()
            fake[site][url] = gzip.compress(body,mtime=0)
    return fake


def changed(site,sources,value,column=None):
    tables = dict(sources)
    url = next(iter(tables))
    lines = gzip.decompress(tables[url]).split(b"\n")
    fields = lines[1].split(b"\t")
    if column is None:
        column = 4 if site=="Nanyang" else 3
    fields[column] = value.encode()
    lines[1] = b"\t".join(fields)
    tables[url] = gzip.compress(b"\n".join(lines))
    return tables


@pytest.mark.parametrize("site,column,value,reason", [
    ("Nanyang",5,"Beta","name_conflict"),("Emory",2,"Beta","name_conflict"),
    ("Emory",1,"102","entrez_conflict"),("Nanyang",0,"unknown","unsupported_id"),
    ("Emory",0,"unknown","unsupported_id")])
def test_bad_row_identity_does_not_change_other_measurements(examples,site,column,value,reason):
    packet = reader.parse_site(site,changed(site,examples[site],value,column))
    assert np.isnan(packet["values"][0]).sum()==(1 if site=="Nanyang" else 6)
    assert np.isfinite(packet["values"][1]).all()
    assert sum(m["rejected"].get(reason,0) for m in packet["diagnostics"]["files"].values())==1


@pytest.mark.parametrize("site", ["Nanyang","Emory"])
def test_bad_width(examples,site):
    tables = dict(examples[site])
    url = next(iter(tables))
    for width in ((5,12) if site=="Nanyang" else (14,16)):
        chunks = gzip.decompress(examples[site][url]).split(b"\n")
        chunks[1] = b"\t".join([b"1"]*width)
        tables[url] = gzip.compress(b"\n".join(chunks))
        with pytest.raises(ValueError):
            reader.parse_site(site,tables)


def valid_gsm(site,state,i):
    anchor = 6123353 + 3*state + i if site=="Nanyang" else 8561792 + 4*i + state
    return "GSM"+str(anchor)


def test_pinned_design():
    spec = reader.specification()
    assert reader.SITES == ("Nanyang","Emory")
    assert set(spec) == set(reader.SITES)
    for site, inventory in spec.items():
        assert len(inventory) == (6 if site=="Nanyang" else 1)
        slots = {}
        for url,meta in inventory.items():
            assert meta["size"] > 4096 and len(meta["header_sha256"]) == 64
            assert url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/")
            for (state,i),column in meta["slots"].items():
                assert (state,i) not in slots and 0 <= column < len(meta["header"])
                slots[state,i] = column
                assert valid_gsm(site,state,i) == meta["gsm"][state,i]
        assert set(slots) == set(np.ndindex(2,3))


@pytest.mark.parametrize("site", ["Nanyang","Emory"])
def test_correct_axes_and_no_selection(examples, site):
    tables = examples[site]
    packet = reader.parse_site(site,dict(reversed(tables.items())))
    assert packet["genes"].tolist() == ["Alpha","Beta","Gamma","Delta","Odd","Repeated","Entrez","Alt"]
    x = packet["values"]
    assert x.shape == (8,2,3) and x.dtype == np.float64 and np.isnan(x[2:]).all()
    np.testing.assert_array_equal(x[0],np.zeros((2,3)))
    np.testing.assert_array_equal(x[1],[[1,2,3],[4,5,6]] if site=="Emory" else
                                   [[.25,.5,.75],[1.,1.25,1.5]])
    diagnostic = packet["diagnostics"]
    assert diagnostic["complete"] == 2 and diagnostic["partial"] == 0
    assert diagnostic["input_files"] == len(tables)
    with pytest.raises(ValueError):
        reader.authenticate(site,tables)


@pytest.mark.parametrize("site", ["Nanyang","Emory"])
@pytest.mark.parametrize("value", ["", "-1", "inf", "NaN", "1e450","1e-500", "0x0", "1_0", " 2", "\x00"])
def test_invalid_numbers(examples, site, value):
    with pytest.raises(ValueError):
        reader.parse_site(site,changed(site,examples[site],value))


@pytest.mark.parametrize("value", ["1.5","9007199254740992","1.0000000000000000000001"])
def test_inexact_integer(examples,value):
    with pytest.raises(ValueError):
        reader.parse_site("Emory",changed("Emory",examples["Emory"],value))


@pytest.mark.parametrize("site", ["Nanyang","Emory"])
@pytest.mark.parametrize("issue", ["missing","extra","swap","truncated","corrupt","trailing",
                                   "multiple","header","order","comments","encoding","width","empty"])
def test_malformed_object(examples,site,issue):
    payloads=dict(examples[site])
    url=next(iter(payloads))
    raw=payloads[url]
    if issue=="missing":
        del payloads[url]
    elif issue=="extra":
        payloads["https://example.com/unknown"] = raw
    elif issue=="swap":
        payloads[url]=next(iter(examples["Nanyang" if site=="Emory" else "Emory"].values()))
    elif issue in ("truncated","corrupt","trailing","multiple"):
        payloads[url]={"truncated":raw[:-3], "corrupt":raw[:-8]+bytes(8),
                       "trailing":raw+b"x","multiple":raw+raw}[issue]
    else:
        text=gzip.decompress(raw)
        header,rest=text.split(b"\n",1)
        payloads[url]=gzip.compress({
            "header":b"wrong"+text, "order":b"\t".join(reversed(header.split(b"\t")))+b"\n"+rest,
            "comments":b"# hidden\n"+text, "encoding":text+b"\xff", "width":text+b"\t1",
            "empty":header+b"\n"
        }[issue])
    with pytest.raises(ValueError):
        reader.parse_site(site,payloads)


def test_partial_is_distinct_from_zero(examples):
    tables=dict(examples["Nanyang"])
    url=next(iter(tables))
    chunks=gzip.decompress(tables[url]).splitlines(keepends=True)
    tables[url]=gzip.compress(b"".join(chunks[:-1]))
    parsed=reader.parse_site("Nanyang",tables)
    assert parsed["diagnostics"]["partial"]==1
    assert parsed["diagnostics"]["complete"]==1
    assert np.isnan(parsed["values"][1]).sum()==1
    assert (parsed["values"][0]==0).all()


@pytest.mark.parametrize("site", ["Nanyang","Emory"])
def test_authentication(site,examples,spec):
    for url,raw in examples[site].items():
        spec[site][url]["size"]=len(raw)
    verified=reader.authenticate(site,examples[site])
    for url,raw in examples[site].items():
        assert reader.authenticate_member(site,url,raw)==verified[url]
        assert verified[url]["sha256"]==reader.digest(raw)
        assert verified[url]["decoded_sha256"]==reader.digest(gzip.decompress(raw))
        spec[site][url]["header_sha256"]="0"*64
        with pytest.raises(ValueError):
            reader.authenticate_member(site,url,raw)
        with pytest.raises(ValueError):
            reader.authenticate_member(site,url+'?redirect',raw)


def test_swapped_or_repeated_nanyang_source(examples,spec):
    site="Nanyang"
    duplicate=dict(examples[site])
    a,b=list(duplicate)[:2]
    duplicate[b]=duplicate[a]
    with pytest.raises(ValueError):
        reader.parse_site(site,duplicate)
