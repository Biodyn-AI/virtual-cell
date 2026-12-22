"""Study 682. Six simultaneous 24 h RNA libraries on the 622 coding axis."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys

import numpy as np

from scripts.systems_tgfb_reference import AXIS, HGNC, ROOT, axis, packet, require, sha, write_json
from scripts.systems_turku import mapping, remap

PLAN = "e68381b54d5dec8ae415393bf1406649a2191cc04b7ff1ca3bd3cd264b991b58"
SOURCE = "337535f3b9126c77df5436c565f5a904d1cfcd8b505a62236e87f08f5670f285"
HEADER = "9efca47ee2d50cbf6b72143dc153c0d5232acc32b736413c7c5fd9fdf69243d6"
DESIGN = "fd7712efd88c9557253405e5b94989afdd078fcf0c86422efcd01f4a5917210e"
FILE = "GSE213111_ARH01_counts.txt.gz"
LIBRARIES = [f"GSM65728{k}" for k in (77,78,79,83,84,85)]
SELECTED = [f"ARH01_{number}{label}" for number in (17,25) for label in "HLM"]
CODE = ["docs/repeat_systems_amsterdam_plan.md","scripts/systems_amsterdam.py",
        "tests/test_systems_amsterdam.py","scripts/systems_turku.py",
        "scripts/systems_tgfb_reference.py","scripts/systems_protein_reference.py"]


def guard(root,paths,output):
    """Reject unregistered analyses, workbooks, assay endpoints and network reads."""
    root = root.resolve()
    allowed = {p.resolve() for p in paths}
    allowed.update((output / folder / ("Amsterdam."+suffix)).resolve()
                   for folder in ("inputs","reliability") for suffix in ("npz","json"))

    def audit(event,args):
        if event=="socket.connect":
            raise PermissionError("No online inputs")
        if event!="open" or not isinstance(args[0],(bytes,str)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if ("score_only" in path.parts or path.suffix.lower() in (".xlsx",".xls",".raw")
                or (path.is_relative_to(root) and path not in allowed)):
            raise PermissionError("Unregistered assay or archive")
    return audit


def read_counts(stream,expected,lookup,size):
    require(stream.readline().startswith(b"# Program:featureCounts v2.0.1;"),"Wrong collection")
    header=stream.readline().decode().rstrip("\r\n").split("\t")
    require(header==expected and len(header)==len(set(header)) and header[0]=="Geneid","Column mismatch")
    fields=[Path(s).name for s in header]
    require(len(set(fields))==len(fields),"Repeated file name")
    selected=[fields.index(f"{name}_Aligned.sortedByCoord.out.bam") for name in SELECTED]
    counts=np.full((size,6),np.nan)
    hits=np.zeros(size,int)
    audit=Counter(rows=0,versioned=0,unsupported_identifier=0,unmapped=0)
    for line in stream:
        values=line.rstrip(b"\r\n").split(b"\t")
        require(len(values)==len(header),"Incomplete input record")
        audit["rows"]+=1
        identifier=re.fullmatch(rb"(ENSG\d{11})(?:\.(\d+))?",values[0])
        if not identifier:
            audit["unsupported_identifier"]+=1
            continue
        audit["versioned"]+=int(identifier[2] is not None)
        pos=lookup.get(identifier[1].decode())
        if pos is None:
            audit["unmapped"]+=1
            continue
        # The 72 unregistered libraries are never converted from bytes.
        row=[values[k] for k in selected]
        require(all(v.isdigit() or v in (b"",b"NA") for v in row),"Invalid count")
        hits[pos]+=1
        if hits[pos]==1 and all(v.isdigit() for v in row):
            counts[pos]=[int(v) for v in row]
        else:
            counts[pos]=np.nan
    valid=np.isfinite(counts).all(1)
    audit.update(mapped_rows=int(hits.sum()),unique_rows=int((hits==1).sum()),
                 duplicated_coding_genes=int((hits>1).sum()),absent=int((hits==0).sum()),
                 incomplete=int(((hits==1)&~valid).sum()),available=int(valid.sum()),
                 joint_zero=int((counts==0).all(1).sum()),basal_zero=int((counts[:,:3]==0).all(1).sum()),
                 treated_zero=int((counts[:,3:]==0).all(1).sum()))
    return counts,dict(audit)


def normalize(genes,counts,minimum=1000):
    positive=(counts>0).all(1)
    require(positive.sum()>=minimum,"Insufficient common positive genes")
    log_counts=np.log(counts[positive])
    scales=np.exp(np.median(log_counts-log_counts.mean(1,keepdims=True),axis=0))
    require(np.isfinite(scales).all() and (scales>0).all(),"Invalid library correction")
    normalized=counts/scales
    basal,treated=normalized[:,:3],normalized[:,3:]
    paired=np.log2(1.+treated)-np.log2(1.+basal)
    # Legacy key from the 667 packet. H, L, M are isotope labels for one pool.
    bank=dict(genes=genes,minutes=np.array([1440]),donors=np.array(list("HLM")),
              valid=np.isfinite(counts).all(1),paired_log2fc=paired,
              basal_counts=basal,treated_counts=treated,basal_mean=basal.mean(1))
    return bank,scales,int(positive.sum())


def replay(stream,lookup,bank,scales):
    """Independently recover every assignment, log median and paired log ratio."""
    next(stream)
    names=next(stream).rstrip(b"\r\n").split(b"\t")
    columns=[]
    for group in (17,25):
        for label in "HLM":
            bit=f"/ARH01_{group}{label}_".encode()
            (pos,)= [k for k,name in enumerate(names) if bit in name]
            columns.append(pos)
    by_gene=defaultdict(list)
    for line in stream:
        values=line.rstrip(b"\r\n").split(b"\t")
        base,sep,version=values[0].partition(b".")
        key=lookup.get(base.decode())
        if key is not None and (not sep or version.isdigit()):
            by_gene[key].append([int(values[j]) if values[j].isdigit() else None for j in columns])
    complete={i:v[0] for i,v in by_gene.items() if len(v)==1 and None not in v[0]}
    require(set(complete)==set(np.flatnonzero(bank["valid"])),"Changed coverage")
    log_ratios=[tuple(math.log(v)-math.log(math.prod(row))/6 for v in row)
                for row in complete.values() if min(row)>0]
    factors=np.array([math.exp(median(col)) for col in zip(*log_ratios,strict=True)])
    rebuilt=np.full_like(bank["paired_log2fc"],np.nan)
    for pos,row in complete.items():
        for j in range(3):
            b,t=row[j]/factors[j],row[j+3]/factors[j+3]
            rebuilt[pos,j]=math.log2((1.+t)/(1.+b))
            require(math.isclose(b,bank["basal_counts"][pos,j],rel_tol=1.e-12)
                    and math.isclose(t,bank["treated_counts"][pos,j],rel_tol=1.e-12),
                    "Normalized counts disagree")
    scale_gap=float(np.max(abs(factors-scales)))
    log2_gap=float(np.nanmax(abs(rebuilt-bank["paired_log2fc"])))
    require(scale_gap<1.e-12 and log2_gap<1.e-12,"Independent extraction differs")
    return dict(scale_gap=scale_gap,log2_gap=log2_gap,positive=len(log_ratios))


def issue(analyses,output):
    stage=analyses/"2026-12-18-systems-amsterdam"
    screen=analyses/"2026-12-18-systems-paired-screen"
    source=stage/"source"/FILE
    header=screen/"geo-columns.json"
    design=screen/"24h-design.txt"
    hgnc=analyses/"2026-12-18-systems-cell/sources/hgnc_complete_set.txt"
    atlas=analyses/"2026-12-18-systems-atlas/issued/metadata.npz"
    require(output.resolve().is_relative_to(stage.resolve()),"Unregistered destination")
    pins={header:HEADER,design:DESIGN,stage/"plan.md":PLAN,source:SOURCE,hgnc:HGNC,atlas:AXIS}
    sys.addaudithook(guard(analyses,pins,output))
    code={k:sha(ROOT/k) for k in CODE}
    require(code[CODE[0]]==PLAN and all(sha(p)==v for p,v in pins.items()),"Changed release")
    ref=json.loads(header.read_bytes())
    require(len(ref["columns"])==84 and source.stat().st_size==8360157,"Changed matrix")
    with source.open("rb") as f:
        require(sha256(f.read(2048)).hexdigest()==ref["prefix"],"Changed prefix")
    samples=design.read_text().split("!Sample_title = ")[1:]
    for k,(gsm,name) in enumerate(zip(LIBRARIES,SELECTED,strict=True)):
        (sample,)=[r for r in samples if f"!Sample_geo_accession = {gsm}\n" in r]
        condition="TNF" if k<3 else "TNF+IFNgamma"
        require(sample.startswith(f"{condition}_24h-SILAClabel-{name[-1]}\n")
                and f"!Sample_description = {name}\n" in sample and "GRCh38.104" in sample
                and "FeatureCounts" in sample,"Changed library assignment")
    genes,_,_=axis(analyses)
    with np.load(atlas) as f, hgnc.open() as stream:
        ensembl=f["ensembl"]
        lookup=mapping(genes,ensembl,csv.DictReader(stream,delimiter="\t"))
    with gzip.open(source,"rb") as f:
        counts,audit=read_counts(f,ref["columns"],lookup,len(genes))
    bank,scales,positive=normalize(genes,counts)
    audit.update(positive=positive,axis=len(genes),source_hgnc_ids=len(lookup),
                 missing_id=int((ensembl=="").sum()),nonunique_or_invalid_id=int(np.count_nonzero(ensembl)-len(lookup)))
    with hgnc.open() as f:
        second=remap(genes,ensembl,csv.DictReader(f,delimiter="\t"))
    require(lookup==second,"Different Ensembl ownership")
    with gzip.open(source,"rb") as f:
        checks=replay(f,second,bank,scales)
    mean=bank["paired_log2fc"].mean(1)
    require(checks["positive"]==positive and np.array_equal(np.isfinite(mean),bank["valid"]),
            "Different support")
    require(all(sha(p)==v for p,v in pins.items()) and all(sha(ROOT/k)==v for k,v in code.items()),
            "Changed source")
    details=dict(study=682,site="Amsterdam",minutes=[1440],ligand="IFNgamma",ng_ml=10,
                 source_sha256=SOURCE,hgnc=HGNC,atlas=AXIS,plan=PLAN,code=code,genes=len(genes),
                 rna_available=audit["available"],coverage=audit,verification=checks,
                 provenance={str(k.relative_to(analyses)):v for k,v in pins.items()},
                 size_factors=dict(zip(SELECTED,scales.tolist())),
                 design=dict(program="Amsterdam pooled blood outgrowth endothelial cells",
                             source="GSE213111",build="GRCh38.104",treatment="TNF+IFNgamma 10 ng/mL each",
                             control="TNF 10 ng/mL",samples=dict(zip(SELECTED,LIBRARIES)),
                             replicates=[3,3],donor_pools=1,donors_key="H,L,M are isotope labels",
                             assay="Mean matched log2 ratio of normalized counts plus one"))
    for folder in ["inputs","reliability"]:
        out=output/folder
        out.mkdir(parents=True,exist_ok=False)
        path=out/"Amsterdam.npz"
        if folder=="inputs":
            pin=packet(path,genes,mean)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f,**bank)
            with np.load(path) as restored:
                require(set(restored.files)==set(bank),"Unexpected fields")
                for key,v in bank.items():
                    np.testing.assert_array_equal(restored[key],v)
            pin=sha(path)
        record=out/"Amsterdam.json"
        write_json(record,dict(**details,stage=folder,files={path.name:pin}))
        print(folder,sha(record),pin)
    print(json.dumps(audit,sort_keys=True),checks)


if __name__=="__main__":
    issue(Path(sys.argv[1]),Path(sys.argv[2]))
