"""Study 808. Guarded manufactured first lines and single-row workbook prefixes."""
from email.message import Message
import gzip
from io import BytesIO
from types import SimpleNamespace
import zipfile
import zlib

import pytest

from scripts import systems_redistribution_differentiation as reader


def msg():
    f=Message()
    f["Content-Length"]="30"
    f["Content-Range"]="bytes 10-39/100"
    f["Last-Modified"]="today"
    return SimpleNamespace(status=206,url="https://example.com/test",headers=f,read=lambda n:bytes(n))


@pytest.mark.parametrize("case",["ok","redirect","status","no_range","whole","extra","missing",
                                  "wrong_start","encoding","location","duplicate","modified","truncate"])
def test_before_read(case):
    response=msg()
    meta=dict(url=response.url,modified="today",size=100)
    fields=response.headers
    if case=="redirect":
        response.url+="?else"
    if case=="status":
        response.status=200
    if case=="no_range":
        del fields["Content-Range"]
    if case=="whole":
        fields.replace_header("Content-Range","bytes 0-99/100")
    if case=="extra":
        fields.replace_header("Content-Range","bytes 10-40/100")
    if case=="missing":
        del fields["Content-Length"]
    if case=="wrong_start":
        fields.replace_header("Content-Range","bytes 9-38/100")
    if case=="encoding":
        fields["Content-Encoding"]="gzip"
    if case=="location":
        fields["Location"]=response.url
    if case=="duplicate":
        fields["Content-Length"]="30"
    if case=="modified":
        fields.replace_header("Last-Modified","changed")
    if case=="ok":
        assert reader.transfer(response,meta,10,30)==bytes(30)
        return
    response.read = (lambda n:b"") if case=="truncate" else (lambda n:pytest.fail("Invalid response consumed"))
    with pytest.raises(ValueError):
        reader.transfer(response,meta,10,30)


def fixture(mode):
    names=["ID"]+[f"{chr(65+i%3)}_D{i}_HP" for i in range(12)]
    cells=[]
    for j,key in enumerate(names):
        n = j if mode!="gap" or j!=4 else 6
        if mode=="inline":
            payload=f't="inlineStr"><is><t>{key}</t></is>'
        elif mode=="number":
            payload='t="n"><v>7</v>'
        else:
            payload=f't="s"><v>{n}</v>'
        cells.append(f'<c r="{chr(65+j)}1" {payload}</c>')
    row = '<row r="1">'+"".join(cells)+"</row>"
    if mode=="wrong":
        row = row.replace('row r="1"','row r="2"')
    first = ("<worksheet><sheetData>"+row).encode()
    strings = ("<sst>"+"".join("<si><t>"+v+"</t></si>" for v in names)).encode()
    stream=BytesIO()
    with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED) as out:
        out.writestr("xl/worksheets/sheet1.xml",first+b'<row r="2">FORBIDDEN</row></sheetData></worksheet>')
        if mode not in ("inline","absent"):
            out.writestr("xl/sharedStrings.xml",strings+b"<si><t>FORBIDDEN</t></si></sst>")
        if mode=="multiple":
            out.writestr("xl/worksheets/sheet2.xml",b"FORBIDDEN")
    return stream.getvalue(),names,first,strings


def guard(monkeypatch,expected):
    make = zlib.decompressobj
    obtained = []
    class Counter:
        def __init__(self,*args):
            self.reader=make(*args)
            self.index=len(obtained)
            obtained.append(bytearray())
        def decompress(self,source,limit):
            i=self.index
            assert limit==1 and i<len(expected) and len(obtained[i])<len(expected[i])
            block=self.reader.decompress(source,limit)
            obtained[i].extend(block)
            return block
        @property
        def unconsumed_tail(self):
            return self.reader.unconsumed_tail
    monkeypatch.setattr(zlib,"decompressobj",Counter)
    return obtained


@pytest.mark.parametrize("mode",["inline","shared","wrong","multiple","absent","gap","number"])
def test_first_row_only(mode,monkeypatch):
    book,names,first,strings=fixture(mode)
    expected=[first] if mode=="inline" else [first,strings]
    seen=guard(monkeypatch,expected)
    requests=[]
    def get(offset,n):
        assert 0<=offset and 0<n<len(book) and offset+n<=len(book)
        requests.append((offset,n))
        return book[offset:offset+n]
    if mode in ("inline","shared"):
        header=reader.excel(get,len(book))
        assert header["header"]==names and seen==expected
    else:
        with pytest.raises(ValueError):
            reader.excel(get,len(book))
        assert len(seen)<=1
    assert requests[0]==(len(book)-22,22)


def test_gzip_limit(monkeypatch):
    line=("\t".join(["gene"]+["sample"+str(i) for i in range(12)])+"\n").encode()
    member=gzip.compress(line+b"FORBIDDEN\n")
    seen=guard(monkeypatch,[line])
    assert len(reader.brown(member)["header"])==13 and seen==[line]


@pytest.mark.skipif(not reader.ROOT.is_dir(),reason="Archived study materials are on EXTERNAL_USB")
def test_ledger_verified():
    ledger=reader.ledger(reader.ROOT)
    assert list(ledger)==["Brown","Leuven"]
    for site,entry in ledger.items():
        assert len(entry["selected"])==12 and entry["head"]["size"]>16384
        if site=="Leuven":
            assert {r["alias"] for r in entry["selected"] if r["rep"]==1}=={
                    "A_D0_HP","A_D0_TotRNA","A_D20_HP","A_D20_TotRNA"}


@pytest.mark.parametrize("line",[
    b'<worksheet><sheetData><row r="1"/>',
    b'<worksheet xmlns="http://example.test"><sheetData><row r="1"><c r="A1"/></row>',
    b'<x:sheetData xmlns:x="http://example.test"><x:row r="1"></x:row>'])
def test_output_boundary_includes_self_closing_and_prefixed_rows(line,monkeypatch):
    z=zlib.compressobj(wbits=-15)
    fake=z.compress(line+b"FORBIDDEN")+z.flush()
    seen=guard(monkeypatch,[line])
    row,digest=reader.first(fake,"row",1)
    assert len(row)==1 and seen==[line] and len(digest)==64


def design():
    records,labels=[],[]
    for arm,a,b in (("control","Stem",""),("treated","Differentiated","Diff")):
        for fraction,f,g in (("input","Total","totalRna"),("poly","Polysome-associated","polysomes")):
            for rep in (1,2,3):
                title=f"{a} {f} RNA - Sample {rep}"
                records.append(dict(gsm="GSM"+str(len(records)),arm=arm,fraction=fraction,rep=rep,
                                    title=title,alias=title))
                labels.append(f"gbm{rep}{b}_{g}")
    return records,["#geneid",*reversed(labels),"description"]


@pytest.mark.parametrize("case",["reversed","wrong_rep","extra","missing","duplicate","rep_shift",
                                  "wrong_arm","wrong_annotation","same_gsm","wrong_title","wrong_alias"])
def test_assignment(case):
    rows,labels=design()
    if case=="wrong_rep":
        labels[1]="gbm4Diff_polysomes"
    if case=="extra":
        labels.insert(4,"gbm2_MethylControl")
    if case=="missing":
        labels.pop(4)
    if case=="duplicate":
        labels[3]=labels[1]
    if case=="rep_shift":
        rows[0]["rep"]=3
    if case=="wrong_arm":
        rows[0]["arm"]="differentiated"
    if case=="wrong_annotation":
        labels[0]="description"
    if case=="same_gsm":
        rows[3]["gsm"]=rows[0]["gsm"]
    if case=="wrong_title":
        rows[0]["title"]="Stem Methyl RNA Control Total - Sample 1"
    if case=="wrong_alias":
        rows[5]["alias"]=rows[4]["alias"]
    if case=="reversed":
        assert reader.brown_columns(rows,labels)=={"GSM"+str(i):12-i for i in range(12)}
    else:
        with pytest.raises(ValueError):
            reader.brown_columns(rows,labels)


@pytest.mark.skipif(not reader.ROOT.is_dir(),reason="Archived study materials are on EXTERNAL_USB")
def test_issue_keeps_unresolved_site_and_excluded_samples_out():
    packet=reader.issue(reader.ROOT)
    brown,leuven=packet["sites"].values()
    assert packet["study"]==808 and packet["column_base"]==0 and brown["status"]=="ready"
    assert [r["column"] for r in brown["samples"]]==[4,1,5,2,6,3,10,7,11,8,12,9]
    assert set(brown["all_columns"])=={f"GSM{i}" for i in range(3138101,3138113)}
    assert leuven["status"]=="unresolved" and len(leuven["samples"])==12
    assert all("column" not in r and "label" not in r for r in leuven["samples"])
    assert "header" not in leuven["files"]["GSE173106_HitCounts.xlsx"]
    assert leuven["reason"]=="Shared strings not contiguous from zero"
