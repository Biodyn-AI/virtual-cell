"""Study 795. Artificial RNA tables and isolated human identifier dictionaries."""
import gzip

import numpy as np
import pytest

from scripts import systems_redistribution_reader as reader
from scripts import systems_oxygen_roster as roster
from scripts import systems_serum_roster as serum


COLS = {"Colorado":[23,24,25,20,21,22,17,18,19,14,15,16],
        "Karolinska":[1,3,5,2,4,6,7,9,11,8,10,12]}


def stable(i):
    return f"ENSG{i:011d}"


@pytest.fixture
def spec(monkeypatch):
    genes = ("Alpha","Beta","Gamma","Delta","Odd","Multi")
    records = [dict(symbol=g,hgnc_id=f"HGNC:{i}",status="Approved",ensembl_gene_id=stable(i),
                    entrez_id=str(100+i),prev_symbol="",alias_symbol="")
               for i,g in enumerate((*genes,"NC"),1)]
    records[0]["prev_symbol"] = "oldAlpha"
    records[-1].update(ensembl_gene_id=stable(6),entrez_id="106",alias_symbol="Delta")
    base = serum.catalog(genes,[r["hgnc_id"] for r in records[:6]],
                         [r["ensembl_gene_id"] for r in records[:6]],
                         ("1","2","X","MT","contig","3"),records)
    fixture = roster.catalog(base,records)
    monkeypatch.setattr(roster,"reference",lambda:fixture)
    spec = reader.specification()
    monkeypatch.setattr(reader,"specification",lambda:spec)
    return spec


def bodies(spec,site,ids=None,names=None):
    [(url,meta)] = spec[site].items()
    table = reader.header_line(meta)
    ids = ids or ["102",stable(1)+".8","Gamma","Delta",stable(5),stable(6),"106","unknown"]
    names = names or ["Beta","oldAlpha","Gamma","Delta","Odd","Multi","Multi","unknown"]
    for row,(key,name) in enumerate(zip(ids,names,strict=True)):
        fields = ["not a count"]*len(meta["header"])
        fields[0] = key
        if site=="Colorado":
            fields[1] = name
        for i,col in enumerate(COLS[site]):
            fields[col] = str(row*12+i)
        table += ("\t".join(fields)+"\n").encode()
    return {url:gzip.compress(table,mtime=0)}


def test_enrollment_matches_both_axes():
    assert reader.SITES==tuple(COLS)
    for site,spec in reader.specification().items():
        [(url,meta)] = spec.items()
        assert url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/series/")
        assert len(meta["header"])==(44 if site=="Colorado" else 25)
        assert [meta["slots"][i] for i in np.ndindex(2,2,3)]==COLS[site]
        assert len(set(meta["gsm"].values()))==12
        assert meta["size"]==(2083637 if site=="Colorado" else 824015)


@pytest.mark.parametrize("site",COLS)
def test_orientation_missing_and_opaque_fields(spec,site):
    payloads = bodies(spec,site)
    packet = reader.parse_site(site,payloads)
    x = packet["values"]
    assert x.dtype==np.float64 and x.shape==(6,2,2,3)
    assert packet["genes"].tolist()==["Alpha","Beta","Gamma","Delta","Odd","Multi"]
    want = np.arange(36).reshape(3,2,2,3)
    np.testing.assert_array_equal(x[:3],want[[1,0,2]])
    assert np.isnan(x[3:]).all()
    diag = packet["diagnostics"]
    assert (diag["complete"],diag["partial"],diag["absent"])==(3,0,3)
    assert diag["files"][next(iter(payloads))]["rejected"]=={"chromosome":1,"unsupported_id":4}


def test_secondary_cannot_rescue_or_contradict(spec):
    site = "Colorado"
    tables = bodies(spec,site,[stable(1),"unknown","103",stable(4)],["Beta","Beta","-","Delta"])
    packet = reader.parse_site(site,tables)
    assert np.isnan(packet["values"][:2]).all()
    assert np.isfinite(packet["values"][2:4]).all()


@pytest.mark.parametrize("site",COLS)
@pytest.mark.parametrize("other",["Alpha",stable(1)+".7","101","101.0",stable(1)+";unknown"])
def test_duplicate_excludes_every_claim(spec,site,other):
    tables = bodies(spec,site,[stable(1),other],["Alpha","unrecognized"])
    assert np.isnan(reader.parse_site(site,tables)["values"]).all()


@pytest.mark.parametrize("site",COLS)
@pytest.mark.parametrize("ids",[["0","1"],["1","2"]])
def test_counter_ambiguity(spec,site,ids):
    with pytest.raises(ValueError):
        reader.parse_site(site,bodies(spec,site,ids,["Alpha","Beta"]))


@pytest.mark.parametrize("site",COLS)
@pytest.mark.parametrize("bad",["", "0.001", "-1", "inf", "NaN", "1e450","1e-500",
                                "1.00000000000000000001"," 2","0x01","1_0","9007199254740992"])
def test_unmapped_row_still_validated(spec,site,bad):
    [(url,body)] = bodies(spec,site).items()
    lines = gzip.decompress(body).splitlines()
    fields = lines[-1].split(b"\t")
    fields[COLS[site][-1]] = bad.encode()
    lines[-1] = b"\t".join(fields)
    with pytest.raises(ValueError):
        reader.parse_site(site,{url:gzip.compress(b"\n".join(lines))})


@pytest.mark.parametrize("site",COLS)
def test_member_and_complete_file_size(spec,site):
    tables = bodies(spec,site)
    [(url,body)] = tables.items()
    with pytest.raises(ValueError):
        reader.authenticate(site,tables)
    spec[site][url]["size"] = len(body)
    entry = reader.authenticate_member(site,url,body)
    assert reader.authenticate(site,tables)=={url:entry}
    assert entry["sha256"]==reader.digest(body)
    assert entry["decoded_sha256"]==reader.digest(gzip.decompress(body))
    with pytest.raises(ValueError):
        reader.authenticate_member(site,url+"?",body)
    spec[site][url]["header_sha256"] = "0"*64
    with pytest.raises(ValueError):
        reader.authenticate_member(site,url,body)


@pytest.mark.parametrize("site",COLS)
@pytest.mark.parametrize("fault",["mix","url","extra","missing","crc","suffix","truncated",
                                   "concatenated","comments","encoding","width","empty","header","nul"])
def test_invalid_input(spec,site,fault):
    [(url,body)] = bodies(spec,site).items()
    rows = gzip.decompress(body)
    other = next(k for k in COLS if k!=site)
    broken = {"mix":next(iter(bodies(spec,other).values())),"crc":body[:-8]+bytes(8),
              "suffix":body+b"1","truncated":body[:-1],"concatenated":body*2,
              "comments":gzip.compress(b"# no\n"+rows),"encoding":gzip.compress(rows+b"\xff"),
              "width":gzip.compress(rows.rstrip(b"\n")+b"\t1"),"empty":gzip.compress(rows.splitlines(True)[0]),
              "header":gzip.compress(b"another"+rows),"nul":gzip.compress(rows.replace(b"102",b"\x00",1))}
    tables = {url:broken.get(fault,body)}
    if fault=="url":
        tables = {url+"?":body}
    if fault=="extra":
        tables.update(bodies(spec,other))
    if fault=="missing":
        tables = {}
    with pytest.raises(ValueError):
        reader.parse_site(site,tables)
