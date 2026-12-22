"""Study 708. Descriptive human MANE transcript annotations, independent of all assays."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from scripts.systems_chromatin import ACCESSIONS, digest, require

PLAN = "48888ef93bb963905fb6e63e72e295edaf4ede31e79751e5c0d2d0ab787f7b96"
REFERENCE = "MANE.GRCh38.v1.4."
PINS = {
    "metadata.npz":"28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264",
    REFERENCE+"summary.txt.gz":"4b3992457556e302a5e47e18a305bb4763718377696ca37d5a6b34df7db630d2",
    REFERENCE+"ensembl_genomic.gtf.gz":"7d19f1d16c39ddb865a01a919a718094e23f7be3a9870b260328b7d14f3a1d0a",
    REFERENCE+"ensembl_rna.fna.gz":"9c7bf91e832ca00528adddae91ded4ca0c8e7dc7c50ec790ecfbe49c400c8f9c",
}
NAMES = ("mrna_nt","cds_nt","utr5_nt","utr3_nt","exon_n","genomic_span_nt","intron_nt","max_intron_nt",
         "gc","gc_cds","gc_utr5","gc_utr3","gc3","leader_entropy","leader_aug_n","leader_gc30")
PRIMARY = dict(ACCESSIONS,Y="NC_000024.10")
STOPS = {"TGA","TAG","TAA"}
REPO = Path(__file__).resolve().parents[1]
PROGRAM = ("scripts/systems_architecture.py","scripts/systems_chromatin.py",
           "tests/test_systems_architecture.py","docs/repeat_systems_architecture_plan.md")


def ready():
    while sys.platform=="darwin" and subprocess.check_output(
            ["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
        time.sleep(8)


def check(passed,reason):
    if not passed:
        raise ValueError(reason)


def match(key,rows):
    """Match the coding catalog, retaining version checks for transcript-level joins."""
    symbol,hgnc,ensembl,chrom = key
    check(len(rows)==1,"no_select" if not rows else "ambiguous_select")
    r = rows[0]
    check(hgnc and r["HGNC_ID"]==hgnc,"hgnc")
    check(r["symbol"]==symbol,"symbol")
    check(ensembl and r["Ensembl_Gene"].split(".")[0]==ensembl,"ensembl")
    check(chrom in PRIMARY and r["GRCh38_chr"]==PRIMARY[chrom],"chromosome")
    return r


def sequences(stream):
    """Collect versioned IDs, leaving every duplicate unavailable."""
    records = {}
    header,parts = "",[]

    def store():
        key = header.split()[0]
        records[key] = None if key in records else (header,"".join(parts).upper())

    for line in stream:
        if line.startswith(">"):
            if header:
                store()
            header,parts = line[1:].strip(),[]
        else:
            parts.append(line.strip())
    if header:
        store()
    return records


def geometry(features,bounds,strand):
    """Map one-based genomic segments into zero-based half-open mRNA coordinates."""
    exons = sorted(features["exon"])
    check(strand in ("+","-") and exons and (exons[0][0],exons[-1][1])==bounds,"exon_bounds")
    gaps = [b[0]-a[1]-1 for a,b in zip(exons,exons[1:])]
    check(all(a<=b for a,b in exons) and all(g>=0 for g in gaps),"exon_overlap")
    offsets,starts,total = [],[],0
    for a,b in exons:
        offsets.append(total)
        starts.append(a)
        total += b-a+1

    def segment(kind):
        spans = []
        for lo,hi in features[kind]:
            i = bisect_right(starts,lo)-1
            check(i>=0 and lo<=hi<=exons[i][1],"feature_outside_exon")
            left = offsets[i]+lo-starts[i]
            right = left+hi-lo+1
            spans.append((left,right) if strand=="+" else (total-right,total-left))
        spans.sort()
        check(spans and all(a[1]==b[0] for a,b in zip(spans,spans[1:])),"broken_"+kind)
        return spans[0][0],spans[-1][1]

    a,b = segment("CDS")
    check((b-a)%3==0 and segment("start_codon")== (a,a+3)
          and segment("stop_codon")== (b,b+3),"codon_geometry")
    return (total,b-a,a,total-b-3,len(exons),bounds[1]-bounds[0]+1,sum(gaps),max(gaps,default=0))


def gc(seq):
    return (seq.count("C")+seq.count("G"))/len(seq) if seq else np.nan


def describe(seq,shape):
    total,coding,leader,trailer = shape[:4]
    check(len(seq)==total==leader+coding+3+trailer,"spliced_length")
    check(not (set(seq)-set("ACGT")),"alphabet")
    end = leader+coding
    check(seq[end:end+3] in STOPS,"stop")
    before,cds,after = seq[:leader],seq[leader:end],seq[end+3:]
    entropy = np.nan
    if leader:
        fractions = np.asarray(list(Counter(before).values()))/leader
        entropy = -float(fractions@np.log2(fractions))
    composition = (gc(seq),gc(cds),gc(before),gc(after),gc(cds[2::3]),entropy,
                   before.count("ATG"),gc(before[-30:]))
    flags = (not cds.startswith("ATG"),any(cds[i:i+3] in STOPS for i in range(0,coding,3)))
    return np.array((*shape,*composition),dtype=float),flags


def ranges(main,others):
    if main is None or not others:
        return np.full(4,np.nan)
    return np.ptp(np.stack([main,*others])[:,:4],axis=0)


def annotation(source):
    """Keep exon and coding intervals only, with one transcript identity record."""
    spans = defaultdict(lambda:defaultdict(list))
    identity = defaultdict(list)
    for i,line in enumerate(source):
        if line.startswith("#"):
            continue
        if i%150000==0:
            ready()
        chrom,_,kind,lo,hi,_,strand,_,text = line.rstrip().split("\t")
        if kind not in ("transcript","exon","CDS","start_codon","stop_codon"):
            continue
        key = re.search(r'transcript_id "([^"]+)"',text)[1]
        chrom = chrom.removeprefix("chr")
        if kind=="transcript":
            attrs = dict(re.findall(r'(\w+) "([^"]+)"',text))
            identity[key].append((attrs,chrom,strand,(int(lo),int(hi)),re.findall(r'tag "([^"]+)"',text)))
        else:
            record = spans[key]
            if record["where"] and record["where"]!=(chrom,strand):
                record["conflict"] = True
            record["where"] = (chrom,strand)
            record[kind].append((int(lo),int(hi)))
    return identity,spans


def measure(row,key,identity,spans,seqs):
    t = row["Ensembl_nuc"]
    check(len(identity[t])==1,"gtf_transcript")
    attrs,chrom,strand,bounds,tags = identity[t][0]
    f = spans[t]
    check(chrom==key[-1] and strand==row["chr_strand"] and (chrom,strand)==f["where"]
          and not f.get("conflict") and bounds==(int(row["chr_start"]),int(row["chr_end"])),"location")
    check(attrs.get("gene_id")==row["Ensembl_Gene"] and attrs.get("gene_name")==key[0]
          and attrs.get("transcript_type")=="protein_coding"
          and attrs.get("db_xref")=="RefSeq:"+row["RefSeq_nuc"]
          and row["MANE_status"].replace(" ","_") in tags,"gtf_identity")
    check(t in seqs and seqs[t] is not None,"sequence_id")
    header,seq = seqs[t]
    locus = f"chromosome:GRCh38:{chrom}:{bounds[0]}:{bounds[1]}:{1 if strand=='+' else -1}"
    tokens = header.split()
    check(locus in tokens and "gene:"+row["Ensembl_Gene"] in tokens
          and "gene_symbol:"+key[0] in tokens,"fasta_identity")
    return describe(seq,geometry(f,bounds,strand))


def collect(keys,rows,gtf,seqs):
    selected,alternate = defaultdict(list),defaultdict(list)
    for row in rows:
        by_id = {"MANE Select":selected,"MANE Plus Clinical":alternate}[row["MANE_status"]]
        by_id[row["HGNC_ID"]].append(row)
    report = defaultdict(list)
    rejected = Counter()
    for i,key in enumerate(keys):
        if i%3000==0:
            ready()
        hgnc = key[1]
        try:
            r = match(key,selected[hgnc])
            main,flags = measure(r,key,*gtf,seqs)
            reason,transcript = "valid",r["Ensembl_nuc"]
        except ValueError as exc:
            main,flags = None,(False,False)
            reason,transcript = str(exc),""
        others = []
        for item in alternate[hgnc]:
            try:
                other,_ = measure(match(key,[item]),key,*gtf,seqs)
                others.append(other)
            except ValueError as exc:
                rejected[str(exc)] += 1
        report["reason"].append(reason)
        report["transcript"].append(transcript)
        report["features"].append(main if main is not None else np.full(len(NAMES),np.nan))
        report["non_aug"].append(flags[0])
        report["internal_stop"].append(flags[1])
        report["plus_n"].append(len(alternate[hgnc]))
        report["plus_valid_n"].append(len(others))
        report["plus_range_nt"].append(ranges(main,others))
    out = {k:np.asarray(v) for k,v in report.items()}
    out["valid"] = out["reason"]=="valid"
    out["names"] = np.asarray(NAMES)
    out.update(dict(zip(NAMES,out["features"].T,strict=True)))
    return out,dict(rejected)


def issue(home):
    atlas = home.parent/"2026-12-18-systems-atlas/issued"
    earlier = home.parent/"2026-12-18-systems-chromatin/sources"
    paths = [root/name for root,name in zip((atlas,earlier,earlier,home/"source"),PINS,strict=True)]
    directory = home/"issued"
    target,receipt = directory/"architecture.npz",directory/"issued.json"
    allowed = {os.path.realpath(p) for p in [*paths,target,receipt,home/"plan.md",*(REPO/f for f in PROGRAM)]}

    def protect(event,args):
        if event=="socket.connect":
            raise PermissionError("Offline only")
        if event=="open" and isinstance(args[0],(bytes,str)):
            path = os.path.realpath(os.fsdecode(args[0]))
            if path.startswith("/Volumes/EXTERNAL_USB/") and path not in allowed:
                raise PermissionError("Unregistered input")
    sys.addaudithook(protect)
    ready()
    require(home/"plan.md",PLAN)
    code = {k:digest(REPO/k) for k in PROGRAM}
    check(code[PROGRAM[-1]]==PLAN,"plan")
    for path in paths:
        require(path,PINS[path.name])
    with np.load(paths[0]) as f:
        keys = list(zip(*(f[k] for k in ("genes","hgnc_id","ensembl","chromosome")),strict=True))
    check(len(keys)==len(set(k[0] for k in keys))==len(set(k[1] for k in keys))==19301,"axis")
    with gzip.open(paths[1],"rt") as source:
        rows = list(csv.DictReader(source,delimiter="\t"))
    with gzip.open(paths[2],"rt") as source:
        gtf = annotation(source)
    ready()
    with gzip.open(paths[3],"rt") as source:
        seqs = sequences(source)
    out,rejected = collect(keys,rows,gtf,seqs)
    out["genes"] = np.asarray([k[0] for k in keys])
    ok = out["valid"]
    check(ok.any() and np.isfinite(out["features"][ok,:8]).all()
          and np.isnan(out["features"][~ok]).all(),"incomplete")
    check(code=={k:digest(REPO/k) for k in PROGRAM},"code")
    directory.mkdir()
    with target.open("xb") as stream:
        np.savez_compressed(stream,**out)
    with np.load(target) as f:
        for k,v in out.items():
            np.testing.assert_array_equal(f[k],v)
    details = dict(reasons=dict(Counter(out["reason"].tolist())),non_aug=int(out["non_aug"].sum()),
                   internal_stop=int(out["internal_stop"].sum()),alternates=int(out["plus_n"].sum()),
                   passing=int(out["plus_valid_n"].sum()),alternate_reasons=rejected,
                   paired=int(np.isfinite(out["plus_range_nt"][:,0]).sum()),
                   feature_coverage=np.isfinite(out["features"]).sum(0).tolist())
    doc = dict(study=708,plan=PLAN,code=code,inputs=PINS,files={target.name:digest(target)},
               names=NAMES,shape=out["features"].shape,valid=int(ok.sum()),summary=details)
    with receipt.open("x") as stream:
        print(json.dumps(doc,indent=2,allow_nan=False),file=stream)
    print(digest(receipt),details,flush=True)


if __name__=="__main__":
    issue(Path(sys.argv[1]).resolve())
