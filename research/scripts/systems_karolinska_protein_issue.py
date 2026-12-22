"""Study 671. Fixed six-ratio TMT extraction and independent replay after joint lock."""
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts import systems_karolinska_protein as assay
from scripts.systems_karolinska_protein_source import preflight, text_rows, worksheet
from scripts.systems_tgfb_reference import axis, fragments, require, sha, write_json, HGNC, AXIS


LOCK="fb1590c5c4ef74ff653a20d0d317e017467c17e360f29ad7bd92ddeeb83e3344"
SOURCE="8e156b4f835bd4473f049a1d2a7fc23c5bc76a7b0555868fd584519a720846a1"
DESIGN="9ab297d3f83d7c6bda307d658e06e71e31c36bda5db2f2ab5490a1a4820bcee7"
HEADERS="d06f7aafb39d88339ced2736f57b94ec0514b1e42a820714123c58371298f641"
SELECT=("N","R","AC","AG","AR","AV")


def resolve(headers,donors):
    first,second=headers
    require(first["A"]=="All identified proteins" and second["D"]=="Gene symbol",
            "Wrong identity or selection")
    canonical={}
    for col,name in first.items():
        match=re.fullmatch(r"S([1-5])-(D[0-9]+)-24h-(G0[23])",name)
        if match:
            canonical[col]=f"{match[3]}_T04_{match[2]}"
    pairs=assay.pair_columns(canonical,donors)
    sets=[1,2,3,2,4,4]
    reporters=["127_N","127_N","129_N","129_N","129_N","127_N"]
    require(tuple(c for cpair in pairs for c in cpair)==SELECT,"Wrong order or pair")
    for col,plex,tag in zip(SELECT,sets,reporters,strict=True):
        require(first[col].startswith(f"S{plex}-") and second[col]==f"Set{plex}: {tag}/131",
                "Changed set assignment or standard")
    return canonical,pairs


def parsed(stream):
    for _,row in ET.iterparse(stream):
        if row.tag.split("}")[-1]!="row":
            continue
        if int(row.get("r"))>2:
            cells={}
            for cell in row.findall("{*}c"):
                key=cell.get("r").rstrip("0123456789")
                if key=="D" or key in SELECT:
                    require(cell.find("{*}f") is None,"Unverified formula")
                    raw=cell.findtext("{*}v")
                    if raw:
                        cells[key]=(cell.get("t","n"),raw)
            yield cells
        row.clear()


def replayed(stream):
    """Independent explicit column scan without parsing the other numerical fields."""
    enabled=re.compile(rb'<c r="(D|N|R|AC|AG|AR|AV)[0-9]+"([^>]*)>')
    for i,raw in enumerate(fragments(stream)):
        if i<2:
            continue
        cells={}
        for match in enabled.finditer(raw):
            if match[2].endswith(b"/"):
                continue
            kind=re.search(rb' t="([^"]+)"',match[2])
            end=raw.index(b"</c>",match.end())
            field=re.search(rb"<v>([^<>]+)</v>",raw[match.end():end])
            if field:
                cells[match[1].decode()]=(kind[1].decode() if kind else "n",field[1].decode())
        yield cells


def observations(blob,replay=False):
    """Decode only the selected cells and their exact shared-string entries."""
    with ZipFile(BytesIO(blob)) as archive:
        with archive.open(worksheet(archive)) as stream:
            selected=list((replayed if replay else parsed)(stream))
        indices={int(text) for cols in selected for kind,text in cols.values() if kind=="s"}
        words={}
        with archive.open("xl/sharedStrings.xml") as stream:
            items=(el for _,el in ET.iterparse(stream) if el.tag.split("}")[-1]=="si")
            for pos,item in enumerate(items):
                if pos in indices:
                    words[pos]="".join(node.text or "" for node in item.findall(".//{*}t"))
                item.clear()
    rows=[]
    for cells in selected:
        symbol=""
        values={}
        for col,(kind,raw) in cells.items():
            token=(words[int(raw)] if kind=="s" else raw).strip()
            if col=="D":
                if kind=="s":
                    symbol=token
            elif token not in {"","NA","#N/A","N/A","NaN","-"}:
                require(kind in ("n","s"),"Non-numeric reporter type")
                number=float(token)
                require(not number<0,"Negative measurement contradicts ratio labels")
                if np.isfinite(number):
                    values[col]=number
        rows.append((symbol,False,values))
    return rows


def second_lookup(rows):
    current=set()
    genes=set()
    pairs=set()
    for r in rows:
        if r["status"]=="Approved":
            s=r["symbol"]
            current.add(s)
            if r["locus_group"]=="protein-coding gene":
                genes.add(s)
            pairs.update((prev,s) for prev in r["prev_symbol"].split("|") if prev)
    multiplicities=Counter(p for p,_ in pairs)
    names={p:s for p,s in pairs if multiplicities[p]==1 and s in genes and p not in current}
    return {**names,**{s:s for s in genes}}


def issue(study,destination):
    analyses=study.parent
    meta=preflight(analyses,LOCK)
    design=study/"design.json"
    headers=study/"headers.json"
    require(sha(design)==DESIGN and sha(headers)==HEADERS,"Changed column dictionary")
    specification=json.loads(design.read_text())
    donors,unit=specification["donors"],specification["unit"]
    blob=(study/"private/MOESM3.xlsx").read_bytes()
    require(assay.authenticated(blob,meta,json.loads((study/"received.json").read_text())["etag"])
            ==SOURCE,"Wrong workbook")
    labels=text_rows(blob)
    require(labels==json.loads(headers.read_bytes()),"Source headers changed")
    canonical,pairs=resolve(labels,donors)
    require(list(map(list,pairs))==specification["pairs"] and unit=="linear","Changed method")
    genes,lookup,_=axis(analyses)
    hgnc=analyses/"2026-12-18-systems-cell/sources/hgnc_complete_set.txt"
    with hgnc.open() as stream:
        mapping=second_lookup(csv.DictReader(stream,delimiter="\t"))
    require(mapping==lookup,"Discrepant approved or previous symbols")
    with np.load(analyses/"2026-12-18-systems-turku/inputs/Turku.npz") as rna:
        np.testing.assert_array_equal(genes,rna["genes"])
        np.testing.assert_array_equal(rna["minutes"],[1440])
        eligible=rna["valid"][:,0]
    rows=observations(blob)
    packet=assay.extract(genes,lookup,rows,pairs,unit)
    independent=observations(blob,True)
    require(independent==rows,"Different selected records")
    gap=assay.verify(packet,mapping,independent,canonical,donors,unit)
    assigned=Counter()
    for label,_,_ in rows:
        members={x.strip() for x in label.split(";") if x.strip()}
        if len(members)==1 and (gene:=mapping.get(members.pop())):
            assigned[gene]+=1
    proteins=int(packet["valid"].sum())
    joint=int((packet["valid"][:,0]&eligible).sum())
    coverage=dict(rows=len(rows),assigned_rows=sum(assigned.values()),
                  duplicate_genes=sum(n>1 for n in assigned.values()),
                  incomplete=sum(n==1 for n in assigned.values())-proteins,
                  proteins=proteins,joint=joint,qualifies=joint>=1000)
    require(meta==preflight(analyses,LOCK),"Provenance changed")
    folder=destination/"score_only"
    folder.mkdir(exist_ok=False,mode=0o700,parents=True)
    path=folder/"Turku.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**packet)
    with np.load(path) as saved:
        require(set(saved.files)==set(packet),"Extra or missing fields")
        for key,value in packet.items():
            np.testing.assert_array_equal(saved[key],value)
    code={p.name:sha(p) for p in Path(__file__).parent.glob("systems_karolinska_protein*.py")}
    receipt=folder/"Turku.json"
    write_json(receipt,dict(study=671,site="Turku",plan=assay.PLAN,assessment=assay.ASSESSMENT,
                           forecast=LOCK,inventory=assay.INVENTORY,rna=assay.RNA,
                           rna_receipt=assay.RNA_RECEIPT,source=SOURCE,headers=HEADERS,
                           design_sha256=DESIGN,design=specification,coverage=coverage,
                           verification_gap=gap,files={path.name:sha(path)},code=code,
                           atlas=AXIS,hgnc=HGNC))
    print(coverage,"max discrepancy",gap)
    print("Turku.json",sha(receipt),"Turku.npz",sha(path))


if __name__=="__main__":
    issue(Path(sys.argv[1]),Path(sys.argv[2]))
