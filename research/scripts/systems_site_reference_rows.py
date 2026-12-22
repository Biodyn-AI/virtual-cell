"""Bind the 656 early panel to source row keys without reading any response column."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts.systems_phosphosites import PINS, digest, sequences, verify
from scripts.systems_phosphosites_overlap import FENG, site_of, unique_peptides

DESIGN = "5c961def692b63d2417e0cc62c30e1b1750af5f513c118718333c970aeef507c"
HEAD = tuple([f"MCF10A_Control_R{i}_0{i}" for i in (1,2)]+[
    f"MCF10A_EGF_{t}m_R{i}_{j*2+i:02d}" for j,t in enumerate((2,4,8,12),1) for i in (1,2)])
SHEETS = {3:("ACEG",("Peptide","UniProt","Residue","AScore"),"HIJKLMNOPQ"),
          2:("AB",("Peptide","UniProt"),"EFGHIJKLMN")}


def raw_rows(stream,size=1<<18):
    """Stream opaque bytes, preserving physical Excel row identifiers."""
    buf = b""
    previous = 0
    for part in iter(lambda:stream.read(size),b""):
        *chunks,buf = (buf+part).split(b"</row>")
        for chunk in chunks:
            tag = re.search(rb'<row r="(\d+)"[^>]*>',chunk)
            if tag is None or int(tag[1])<=previous:
                raise ValueError("Malformed or repeated worksheet row")
            previous = int(tag[1])
            yield previous,chunk[tag.end():]
    if b"<row " in buf:
        raise ValueError("Truncated worksheet")


def columns(body,row,labels,shared):
    """Convert only whitelisted cells. Other bytes remain uninterpreted."""
    fields = {}
    pattern = rb'<c r="(['+labels.encode()+rb'])(\d+)"([^>]*?)(?<!/)><v>([^<>]+)</v></c>'
    for col,number,attrs,token in re.findall(pattern,body):
        key = col.decode()
        if int(number)!=row or key in fields:
            raise ValueError("Inconsistent metadata coordinates")
        if b't="s"' in attrs:
            val = shared[int(token)]
            if isinstance(val,bytes):
                val = "".join(ET.fromstring(val).itertext())
                shared[int(token)] = val
        elif key=="G" and row>1:
            val = float(token)
        else:
            raise ValueError("Unexpected metadata format")
        fields[key] = val
    return tuple(fields.get(k) for k in labels)


def identities(book):
    # Shared-string values are parsed lazily and only for selected metadata.
    shared = re.findall(rb"<si>.*?</si>",book.read("xl/sharedStrings.xml"),re.S)
    for sheet,(labels,names,channels) in SHEETS.items():
        with book.open(f"xl/worksheets/sheet{sheet}.xml") as items:
            rows = raw_rows(items)
            n,header = next(rows)
            if n!=1 or columns(header,n,labels+channels,shared)!=names+HEAD:
                raise ValueError("Wrong assay header")
            for number,body in rows:
                yield sheet,number,columns(body,number,labels,shared)


def global_key(marked):
    parts = str(marked).split(".")
    if len(parts)==3 and re.fullmatch(r"(?:[A-Z]|M\*)+",parts[1]):
        return parts[1].replace("*","")
    return None


def build(issued,canonical_file,source,dest):
    verify(issued/"issued.json",DESIGN)
    receipt = json.loads((issued/"issued.json").read_bytes())
    for name,pin in receipt["files"].items():
        verify(issued/name,pin)
    verify(canonical_file,PINS["UP000005640_reviewed.fasta"])
    for name,pin in FENG.items():
        verify(source/name,pin)
    canonical = sequences(canonical_file)
    author = sequences(source/"feng-source.fasta")
    with np.load(issued/"Feng19.npz") as packet:
        sites = dict(zip(packet["channel"],packet["site1"].tolist(),strict=True))
    accessions = {s.split("_")[0] for s in sites}
    pending = []
    with ZipFile(source/"feng-time.xlsx") as book:
        for sheet,row,metadata in identities(book):
            if metadata[1] not in accessions:
                continue
            if sheet==3:
                score = metadata[-1]
                if not isinstance(score,float) or not np.isfinite(score) or score<19:
                    continue
                hit = site_of(metadata,author,canonical)
                if hit:
                    acc,aa,position,seq = hit
                    key = f"{acc}_{aa}{position}"
                    if key in sites:
                        pending.append((sheet,row,acc,seq,sites[key],60 if score>=60 else 19))
            else:
                peptide,acc = metadata
                seq = global_key(peptide)
                if seq and canonical[acc].find(seq)==author[acc].find(seq)>=0:
                    pending.append((sheet,row,acc,seq.replace("I","L"),-1,0))
    peptides = {hit[3] for hit in pending}
    hits_a = unique_peptides(peptides,author)
    hits_b = unique_peptides(peptides,canonical)
    phospho,global_rows = [],[]
    for sheet,row,acc,seq,site,quality in pending:
        if hits_a.get(seq)!=hits_b.get(seq) or hits_a.get(seq)!=acc:
            continue
        # Identical I/L-equivalent strings cannot arise from distinct exact
        # backbones at a single verified location on the same protein.
        key = sha256(seq.encode()).hexdigest()
        if sheet==3:
            phospho.append([row,site,quality,key])
        else:
            global_rows.append([row,acc,key,not bool(set(seq)&set("STY"))])
    for q in (19,60):
        with np.load(issued/f"Feng{q}.npz") as packet:
            if set(packet["site1"])!={s for _,s,v,_ in phospho if v>=q}:
                raise ValueError("Reconstructed panel missing sites")
    bound = {acc for _,acc,_,_ in global_rows}
    preferred = {acc for _,acc,_,clean in global_rows if clean}
    counts = dict(phospho_rows=len(phospho),total_rows=len(global_rows),proteins=len(accessions),
                  with_global=len(bound),with_site_free=len(preferred))
    packet = dict(design=DESIGN,code=digest(Path(__file__)),header=HEAD,counts=counts,
                  phospho=phospho,global_rows=global_rows,inputs=FENG,
                  canonical=PINS["UP000005640_reviewed.fasta"])
    with dest.open("x") as stream:
        json.dump(packet,stream,sort_keys=True,separators=(",",":"))
    print(digest(dest),counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("issued","canonical_file","source","dest"):
        parser.add_argument(name,type=Path)
    build(**vars(parser.parse_args()))
