"""Study 653. Site identity checks only, with no numerical assay readout."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts.systems_phosphosites import approved, digest, sequences, verify

ISSUE = "49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1"
GROSS = "8246fb3191b93d8604eb41cbd04e8dfd0c0bf3ac1a19f40fb52f5375dd508589"
FENG = {"feng-time.xlsx":"4ac36a771cfd7772e0f453af72751f9be933109f52d63df0f2afe24d92ec1cfc",
        "feng-source.fasta":"6227dc7449e3cc56957e6ad69a0c587bf1d38a8ab8ad4da565e27b201fd249e0"}
MARKERS = {
    "CHEK1":("Chk1_pS296",1), "JUN":("c-Jun_pS73",1), "RAF1":("C-Raf_pS338",1),
    "GYS1":("Gys_pS641",-1), "PDPK1":("PDK1_pS241",1), "TSC2":("Tuberin_pT1462",-1),
    "CDK1":("Cdc2_pY15",-1), "ELK1":("Elk1_pS383",1), "STAT3":("Stat3_pY705",1),
    "MET":("P-Met_pY1234_Y1235",1)}
DRIVERS = {"MAPK1","MAPK3","AKT1","AKT2"}


def project(workbook):
    """Match only the four permitted columns before decoding worksheet values."""
    columns = b"ACEG"
    cells = re.compile(rb'<c r="([ACEG])(\d+)"([^>]*?)(?<!/)><v>([^<>]+)</v></c>')
    with ZipFile(workbook) as archive:
        sheet = archive.read("xl/worksheets/sheet3.xml")
        rows = defaultdict(dict)
        needed = set()
        for col,row,attrs,value in cells.findall(sheet):
            k = columns.index(col)
            if k in rows[int(row)]:
                raise ValueError("Repeated metadata cell")
            if b't="s"' in attrs:
                needed.add(int(value))
                rows[int(row)][k] = int(value)
            elif col==b"G":
                rows[int(row)][k] = float(value)
            else:
                raise ValueError("Unexpected identity format")
        del sheet
        strings = {}
        for j,block in enumerate(re.finditer(rb"<si>.*?</si>",archive.read("xl/sharedStrings.xml"),re.S)):
            if j in needed:
                strings[j] = "".join(ET.fromstring(block.group()).itertext())
    def decode(r):
        return tuple(strings[v] if type(v) is int else v for v in (r.get(i) for i in range(4)))
    if decode(rows.pop(1))!=("Peptide","UniProt","Residue","AScore"):
        raise ValueError("Wrong projection or header")
    for row in rows.values():
        yield decode(row)


def site_of(row,author,canonical):
    peptide,acc,residue,_ = row
    if acc not in author or acc not in canonical:
        return None
    parts = str(peptide).split(".")
    match = re.fullmatch(r"([STY])([1-9]\d*)([sty])",str(residue))
    if (len(parts)!=3 or not re.fullmatch(r"[A-Z*]+",parts[1])
            or not match or match[1].lower()!=match[3]):
        return None
    marks = list(re.finditer(r"[STY]\*",parts[1]))
    if len(marks)!=1 or marks[0][0][0]!=match[1]:
        return None
    seq = parts[1].replace("*","")
    start = int(match[2])-1-len(parts[1][:marks[0].start()].replace("*",""))
    if start<0 or any(not ref[acc].startswith(seq,start) for ref in (author,canonical)):
        return None
    return acc,match[1],int(match[2]),seq.replace("I","L")


def unique_peptides(queries,proteins):
    """Check I/L uniqueness across accessions *and* locations on an accession."""
    prefixes = defaultdict(list)
    for q in queries:
        prefixes[q[:6]].append(q)
    short = [s for s in prefixes if len(s)<6]
    found = {}
    for acc,seq in proteins.items():
        seq = seq.replace("I","L")
        for i in range(len(seq)-5):
            for q in prefixes.get(seq[i:i+6],()):
                if seq.startswith(q,i):
                    found[q] = acc if q not in found else None
        for q in short:
            first = seq.find(q)
            if first!=-1:
                found[q] = acc if q not in found and seq.find(q,first+1)==-1 else None
    return {q:a for q,a in found.items() if a is not None}


def feng_identities(folder,canonical,mapping):
    author = sequences(folder/"feng-source.fasta")
    support_by_site = {}
    counts = dict(projected=0,localization19=0,exact=0,unique=0)
    for row in project(folder/"feng-time.xlsx"):
        counts["projected"] += 1
        score = row[-1]
        if not isinstance(score,float) or not np.isfinite(score) or score<19:
            continue
        counts["localization19"] += 1
        hit = site_of(row,author,canonical)
        if hit and hit[0] in mapping:
            counts["exact"] += 1
            support_by_site[hit] = max(support_by_site.get(hit,0),60 if score>=60 else 19)
    queries = {k[-1] for k in support_by_site}
    old,new = unique_peptides(queries,author),unique_peptides(queries,canonical)
    strata = {}
    for (acc,aa,pos,q),quality in support_by_site.items():
        if old.get(q)==new.get(q)==acc:
            key = acc,aa,pos
            strata[key] = max(quality,strata.get(key,0))
    counts["unique"] = len(strata)
    if not strata:
        raise ValueError("No compatible early markers")
    return strata,counts


def support(p):
    groups = defaultdict(list)
    for j,k in enumerate(p["site"]):
        groups[k].append(j)
    summary = {}
    names = p["genes"][p["enzyme_gene"]]
    for k,index in groups.items():
        source = [j for j in index if p["enzyme_node"][j]>=0 and not p["self_edge"][j]]
        summary[k] = dict(source=bool(source),both_nodes=bool(source) and bool(p["substrate_node"][k]>=0),
                          driver=any(names[j] in DRIVERS for j in source),
                          unconditioned=any(p["unconditional"][j] for j in source),
                          orientation=int(p["site_activity"][k]),conflict=bool(p["site_conflict"][k]),
                          plus=[str(names[j]) for j in index if p["operation"][j]==1],
                          minus=[str(names[j]) for j in index if p["operation"][j]==-1])
    return summary


def index_graph(path):
    with np.load(path) as archive:
        p = dict(archive)
    labels = zip(p["accession"].tolist(),p["residue"].tolist(),p["position"].tolist(),strict=True)
    by_site = support(p)
    return {key:by_site[i] for i,key in enumerate(labels)}


def describe(keys,main,extra):
    included = [main[k] for k in keys if k in main]
    return dict(sites=len(keys),primary=len(included),other_only=len((keys-set(main)) & set(extra)),
                oriented=sum(bool(x["orientation"]) for x in included),
                kinase=sum(bool(x["plus"]) for x in included),phosphatase=sum(bool(x["minus"]) for x in included),
                **{flag:sum(x[flag] for x in included)
                   for flag in ("source","both_nodes","driver","unconditioned","conflict")})


def gross_rows(folder,genes,mapping,canonical,main,extra):
    with (folder/"annotations.csv").open() as stream:
        index = {x["MDD_style"].replace("\\_","_"):x for x in csv.DictReader(stream)}
    out = {}
    for g,(label,sign) in MARKERS.items():
        row = index[label]
        segments = label.split("_p")[1].split("_")
        if row["Symbols"]!=g or row["Sites"].split("|")!=segments:
            raise ValueError("Gross channel mismatch")
        acc, = [a for a,i in mapping.items() if genes[i]==g and a in canonical]
        matches = {}
        for segment in segments:
            aa,pos = segment[0],int(segment[1:])
            if canonical[acc][pos-1]!=aa:
                raise ValueError(f"Gross coordinate mismatch for {g} {segment}")
            site = acc,aa,pos
            matches[segment] = dict(human=main.get(site),other=extra.get(site))
        out[g] = dict(antibody=label,accession=acc,proxy=sign,sites=matches)
    return out


def audit(folder,issued,feng,dest):
    verify(issued/"issued.json",ISSUE)
    receipt = json.loads((issued/"issued.json").read_bytes())
    for name,pin in receipt["files"].items():
        verify(issued/name,pin)
    for name in ("hgnc_complete_set.txt","UP000005640_reviewed.fasta","metadata.npz"):
        verify(folder/name,receipt["inputs"][name])
    verify(folder/"annotations.csv",GROSS)
    for name,pin in FENG.items():
        verify(feng/name,pin)
    main = index_graph(issued/"graph.npz")
    other = index_graph(issued/"other_context.npz")
    genes,mapping = approved(folder)
    canonical = sequences(folder/"UP000005640_reviewed.fasta")
    gross = gross_rows(folder,genes,mapping,canonical,main,other)
    print(json.dumps(gross,sort_keys=True),flush=True)
    sites,counts = feng_identities(feng,canonical,mapping)
    dest.mkdir()
    target = dest/"site_metadata.tsv"
    with target.open("x") as stream:
        w = csv.writer(stream,delimiter="\t",lineterminator="\n")
        w.writerow(["accession","residue","position","gene","localization_stratum"])
        for (acc,aa,pos),quality in sorted(sites.items()):
            w.writerow([acc,aa,pos,genes[mapping[acc]],quality])
    early = {str(q):describe({s for s,v in sites.items() if v>=q},main,other) for q in (60,19)}
    report = dict(study=653,graph=ISSUE,code=digest(Path(__file__)),gross_dictionary=GROSS,
                  gross=gross,feng_sources=FENG,feng=early,filter_counts=counts,sites_sha256=digest(target))
    (dest/"overlap.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(early,counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","issued","feng","dest"):
        parser.add_argument(name,type=Path)
    audit(**vars(parser.parse_args()))
