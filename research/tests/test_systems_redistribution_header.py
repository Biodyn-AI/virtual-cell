"""Study 810. Synthetic tests for authenticated workbook metadata and exact first-row limits."""
from hashlib import sha256
from io import BytesIO
import zipfile

import pytest

from scripts import systems_redistribution_header as header


def book(mode):
    cells = ['<c r="A1"/>']
    for i in range(30):
        ref = chr(66+i) if i<25 else "A"+chr(65+i-25)
        cells.append(f'<c r="{ref}1" t="s"><v>{i+2+int(i>1)}</v></c>')
    if mode=="repeat":
        cells[-1] = cells[1]
    if mode=="nontext":
        cells[1] = cells[1].replace('t="s"','t="n"')
    if mode=="negative":
        cells[1] = cells[1].replace('>2<','>-1<')
    if mode=="missing":
        cells.pop()
    line = ('<worksheet><sheetData><row r="1">'+"".join(cells)+"</row>").encode()
    if mode=="later":
        line = line.replace(b'row r="1"',b'row r="2"')
    stream=BytesIO()
    with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED) as out:
        out.writestr(header.SHEET,line+b'<row r="2">FORBIDDEN</row></sheetData></worksheet>')
        out.writestr(header.STRINGS,b"<sst>FORBIDDEN</sst>")
        if mode=="extra":
            out.writestr("xl/worksheets/sheet2.xml",b"FORBIDDEN")
    return stream.getvalue(),line


@pytest.mark.parametrize("mode",["ok","repeat","nontext","negative","missing","later","extra"])
def test_indices_only(mode):
    raw,line=book(mode)
    requests=[]
    def get(offset,n):
        requests.append((offset,n))
        assert len(requests)<=5
        return raw[offset:offset+n]
    if mode!="ok":
        with pytest.raises(ValueError):
            header.indices(get,len(raw))
        return
    record=header.indices(get,len(raw))
    assert len(requests)==5 and record["cells"]["A"] is None
    assert record["cells"]["B"]==2 and record["cells"]["AE"]==32
    assert record["first"]==2 and record["last"]==32 and record["internal_gaps"]==1
    assert record["header_sha256"]==sha256(line).hexdigest()


@pytest.mark.parametrize("mode",["ok","changed","offset","length","extra"])
def test_range_pins(mode):
    requests=[]
    def request(start,n):
        requests.append((start,n))
        return b"abc" if mode!="changed" else b"ABC"
    ranges=[dict(offset=15,length=3,sha256=sha256(b"abc").hexdigest())]
    get=header.replay(ranges,request)
    if mode=="ok":
        assert get(15,3)==b"abc"
    else:
        if mode=="extra":
            get(15,3)
        with pytest.raises(ValueError):
            get(15+int(mode=="offset"),3+int(mode=="length"))
    assert len(requests)==int(mode not in ("offset","length"))


@pytest.mark.skipif(not header.ROOT.is_dir(),reason="Original records on EXTERNAL_USB")
def test_prior_authentication():
    _,meta=header.study808()
    assert meta["size"]==7534193 and len(meta["ranges"])==5
    assert meta["status"]=="unresolved"


@pytest.mark.parametrize("fault",["ok","truncated","long","doctype","wrong","missing","gap","attempt"])
def test_selected_strings_only(fault,monkeypatch):
    labels=[f"sample_{i}" for i in range(30)]
    ids=list(range(30))
    if fault=="long":
        labels[1]="x"*300
    if fault=="gap":
        ids[5]=555
    if fault=="attempt":
        ids.append(30)
    text="".join(f"<si><t>{v}</t></si>" for v in labels)
    if fault=="wrong":
        text=text.replace("<si>","<invalid>",1)
    if fault=="missing":
        text=text.replace("<si><t>sample_0</t></si>","<si/>")
    line=('<sst xmlns="http://test">'+text).encode()
    if fault=="doctype":
        line=b"<!DOCTYPE sst>"+line
    make=header.zlib.decompressobj
    compressor=header.zlib.compressobj(wbits=-15)
    payload=compressor.compress(line+b"<si><t>FORBIDDEN</t></si></sst>")+compressor.flush()
    if fault=="truncated":
        payload=payload[:10]
    seen=bytearray()
    class Marker:
        def __init__(self,*args):
            self.decoder=make(*args)
        def decompress(self,source,limit):
            assert limit==1 and len(seen)<len(line)
            block=self.decoder.decompress(source,limit)
            seen.extend(block)
            return block
        @property
        def unconsumed_tail(self):
            return self.decoder.unconsumed_tail
    monkeypatch.setattr(header.zlib,"decompressobj",Marker)
    if fault=="ok":
        values,digest=header.contiguous(payload,ids)
        assert values==labels and bytes(seen)==line and digest==sha256(line).hexdigest()
    else:
        with pytest.raises(ValueError):
            header.contiguous(payload,ids)
        if fault in ("attempt","gap"):
            assert not seen


@pytest.mark.skipif(not header.ROOT.is_dir(),reason="Original records on EXTERNAL_USB")
def test_handoff():
    _,ids=header.handoff()
    assert ids["cells"]["O"]==57530 and ids["internal_gaps"]==57500


def roster():
    names={}
    selected=[]
    for i,day in enumerate(("D0","D12","D12X","D20","D20X")):
        for j,rep in enumerate("ABC"):
            for k,fraction in enumerate(("TotRNA","HP")):
                gsm="GSM"+str(5259800+6*i+2*j+k)
                alias=f"{rep}_{day}_{fraction}"
                names[gsm]=alias
                if day in ("D0","D20"):
                    selected.append(dict(gsm=gsm,alias=alias,arm="treated" if i else "control",
                                         rep=j+1,fraction="poly" if k else "input",
                                         title=f"hiPSCs_{day}_{fraction}_rep{rep}"))
    labels=["ENSEMBL"]+[s.replace("_",".") for s in reversed(list(names.values())) if s!="B_D20X_HP"]
    labels.insert(14,None)
    return names,selected,labels


@pytest.mark.parametrize("case",["shuffled","wrong_day","duplicate","extra","unknown","wrong_rep","wrong_alias",
                                 "wrong_annotation","missing_target","guess","wrong_null","missing_slot"])
def test_assignment_without_imputing_o1(case):
    names,selected,labels=roster()
    if case=="wrong_day":
        selected[8]["arm"]="control"
    if case=="duplicate":
        labels[7]=labels[1]
    if case=="extra":
        labels.append("another")
    if case=="unknown":
        labels[1]="unknown"
    if case=="wrong_rep":
        selected[9]["rep"]=3
    if case=="wrong_alias":
        selected[0]["alias"]=selected[1]["alias"]
    if case=="wrong_annotation":
        labels[0]="A.D20X.HP"
    if case=="missing_target":
        labels[labels.index("B.D20.HP")]="B.D20X.HP"
    if case=="guess":
        labels[14]="B.D20X.HP"
    if case=="wrong_null":
        labels[14],labels[1]=labels[1],labels[14]
    if case=="missing_slot":
        selected.pop()
    if case=="shuffled":
        all_columns=header.assign(names,selected,labels)
        assert len(all_columns)==29
        assert all(labels[j]==names[gsm].replace("_",".") for gsm,j in all_columns.items())
        assert 14 not in all_columns.values() and all(row["gsm"] in all_columns for row in selected)
    else:
        with pytest.raises(ValueError):
            header.assign(names,selected,labels)


@pytest.mark.skipif(not header.ROOT.is_dir(),reason="Original records on EXTERNAL_USB")
def test_receipt_keeps_brown_and_excludes_all_unmatched():
    receipt=header.issue()
    brown,leuven=receipt["sites"].values()
    assert receipt["study"]==810 and receipt["column_base"]==0 and set(receipt["sites"])=={"Brown","Leuven"}
    assert brown["samples"]==header.study808()[0]["sites"]["Brown"]["samples"]
    assert brown["annotations"]==[0,13] and brown["excluded_columns"]==[]
    assert leuven["annotations"]==[0] and leuven["unresolved_columns"]==[14]
    assert 14 in leuven["excluded_columns"] and len(leuven["excluded_columns"])==18
    assert [r["column"] for r in leuven["samples"]]==[16,1,17,2,18,3,25,10,26,11,27,12]
    assert leuven["files"][header.NAME]["header"][14] is None
    for site in (brown,leuven):
        assert len(site["selected_columns"])==12 and site["status"]=="ready"
        assert set(site["selected_columns"].values()).isdisjoint(site["excluded_columns"])
