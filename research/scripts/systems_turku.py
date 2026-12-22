"""Study 667. Six registered RNA libraries from the Karolinska-led human iTreg program."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from scripts.systems_tgfb_reference import AXIS, HGNC, ROOT, axis, packet, require, sha, write_json

PLAN = "600c9a32d6df0b1bde867bfeee19c015b582424db07b669a377cac38acc5d90d"
SOURCE = "db489beeb44ee02bbaceeb7659fb87ed7e025b853fc0b6003febee70de22db04"
HEAD = "5ad1bf750bc008c672b1a9fe26a0bcc9d8b398529dc1ad76cadfc3da067316c7"
DESIGN = "0cfcedb94e56654a082623b879c44b900ce7ece71f9f3d0990932a33dd327c10"
COLUMNS = "1ca7db1fef2f74f19def53b69da869bb2c675a308e0bb89d12c20effdc780f06"
FILE = "GSE94396_iTreg_DESeq2_normalized_counts.txt.gz"
LIBRARIES = ["GSM2474595","GSM2474617","GSM2474638","GSM2474600","GSM2474665","GSM2474642"]
DONORS = ("A","B","D")
SELECTED = [f"G0{g}_T04_{d}" for g in (2,3) for d in DONORS]
CODE = ["docs/repeat_systems_turku_plan.md","scripts/systems_turku.py","tests/test_systems_turku.py",
        "scripts/systems_tgfb_reference.py","scripts/systems_protein_reference.py"]


def guard(base, paths, output):
    """Only permit the registered analysis inputs and exact output packet names."""
    root = Path(base).resolve()
    allowed = {p.resolve() for p in paths}
    allowed.update((output / folder / ("Turku."+suffix)).resolve()
                   for folder in ("inputs","reliability") for suffix in ("npz","json"))
    def audit(event,args):
        if event != "open" or not isinstance(args[0],(bytes,str)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if ("score_only" in path.parts or path.suffix in (".xlsx",".xls",".raw")
                or (path.is_relative_to(root) and path not in allowed)):
            raise PermissionError("Unregistered assay or archive")
    return audit


def mapping(genes,ensembl,records):
    owners = defaultdict(set)
    for row in records:
        if row["status"]=="Approved" and row["ensembl_gene_id"]:
            owners[row["ensembl_gene_id"]].add(row["symbol"])
    lookup = {}
    for j,(g,stable) in enumerate(zip(genes,ensembl,strict=True)):
        if not stable:
            continue
        require(g in owners[stable],"622 symbol does not own this Ensembl identifier")
        if owners[stable]=={g} and re.fullmatch(r"ENSG\d{11}",stable):
            lookup[stable] = j
    return lookup


def summarize(rows,expected,genes,lookup):
    header = next(rows)
    require(header==expected and header[0]=="EnsemblID" and len(set(header))==len(header),
            "Wrong or repeated library names")
    columns = [header.index(name) for name in SELECTED]
    counts = np.full((len(genes),6), np.nan)
    hits = np.zeros(len(genes),int)
    audit = Counter(rows=0,versioned=0,unsupported_identifier=0,unmapped=0)
    for row in rows:
        require(len(row)==len(header),"Incomplete input record")
        audit["rows"] += 1
        identifier = re.fullmatch(r"(ENSG\d{11})(?:\.(\d+))?",row[0])
        if not identifier:
            audit["unsupported_identifier"] += 1
            continue
        audit["versioned"] += int(identifier[2] is not None)
        pos = lookup.get(identifier[1])
        if pos is None:
            audit["unmapped"] += 1
            continue
        # The rest of the matrix stays text. No other arm or time is parsed numerically.
        values = np.array([np.nan if row[k] in ("","NA") else float(row[k]) for k in columns])
        require(not (values<0).any(),"Negative normalized count")
        hits[pos] += 1
        if hits[pos]==1 and np.isfinite(values).all():
            counts[pos] = values
        else:
            counts[pos] = np.nan
    valid = np.isfinite(counts).all(1)
    basal, treated = counts[:,:3],counts[:,3:]
    paired = np.log2(1.+treated)-np.log2(1.+basal)
    audit.update(mapped_rows=int(hits.sum()),unique_rows=int((hits==1).sum()),
                 duplicated_coding_genes=int((hits>1).sum()),
                 absent=int((hits==0).sum()),incomplete=int(((hits==1)&~valid).sum()),
                 available=int(valid.sum()),joint_zero=int((counts==0.).all(1).sum()),
                 basal_zero=int((basal==0.).all(1).sum()),
                 treated_zero=int((treated==0.).all(1).sum()))
    return dict(genes=genes,minutes=np.array([1440]),donors=np.array(DONORS),valid=valid,
                paired_log2fc=paired,basal_counts=basal,treated_counts=treated,
                basal_mean=basal.mean(1)),dict(audit)


def remap(genes,ensembl,records):
    """Rebuild from approved symbol/ID pairs and an independent count of ID owners."""
    pairs = {(r["symbol"], r["ensembl_gene_id"]) for r in records if r["status"]=="Approved"}
    counts = Counter(stable for _,stable in pairs)
    positions = dict(zip(genes,range(len(genes))))
    return {s:positions[g] for g,s in pairs if counts[s]==1 and g in positions
            and len(s)==15 and s.startswith("ENSG") and s[4:].isdigit()
            and s==ensembl[positions[g]]}


def compare(rows,bank,lookup):
    """Second extraction uses label-keyed rows and a logarithm of each direct ratio."""
    buf = defaultdict(list)
    fields = next(rows)
    for values in rows:
        row = dict(zip(fields,values,strict=True))
        base, sep, version = row["EnsemblID"].partition(".")
        if base not in lookup or (sep and not version.isdigit()):
            continue
        six = [row[f"G0{g}_T04_{d}"] for d in "ABD" for g in [2,3]]
        buf[lookup[base]].append([float(v) if v not in ("","NA") else math.nan for v in six])
    rebuilt = np.full_like(bank["paired_log2fc"],np.nan)
    for j,records in buf.items():
        if len(records)==1 and all(map(math.isfinite,records[0])):
            for k,(b,t) in enumerate(zip(records[0][::2],records[0][1::2])):
                require(b==bank["basal_counts"][j,k] and t==bank["treated_counts"][j,k],
                        "Counts or pair changed")
                rebuilt[j,k] = math.log2((1.+t)/(1.+b))
    np.testing.assert_array_equal(np.isfinite(rebuilt).all(1),bank["valid"])
    np.testing.assert_allclose(rebuilt,bank["paired_log2fc"],atol=1.e-12,rtol=0.)
    return float(np.nanmax(abs(rebuilt-bank["paired_log2fc"])))


def issue(analyses,output):
    stage = analyses/"2026-12-18-systems-turku"
    headers = analyses/"2026-12-18-systems-protein-extension/turku_rna_header.json"
    hgnc = analyses/"2026-12-18-systems-cell/sources/hgnc_complete_set.txt"
    atlas = analyses/"2026-12-18-systems-atlas/issued/metadata.npz"
    source = stage/"source"/FILE
    design = stage/"source/rna_design.txt"
    samples = stage/"source/rna_columns.txt"
    require(output.resolve().is_relative_to(stage.resolve()),"Output must stay in the study folder")
    pins = {headers:HEAD,source:SOURCE,design:DESIGN,samples:COLUMNS,hgnc:HGNC,atlas:AXIS,
            stage/"plan.md":PLAN}
    sys.addaudithook(guard(analyses,pins,output))
    code = {k:sha(ROOT/k) for k in CODE}
    require(code[CODE[0]]==PLAN and all(sha(p)==v for p,v in pins.items()),"Changed release")
    manifest = json.loads(headers.read_bytes())
    require(len(manifest["header"])==82 and source.stat().st_size==11292765,"Changed source")
    with source.open("rb") as stream:
        require(sha256(stream.read(2048)).hexdigest()==manifest["compressed_sha256"],"Wrong prefix")
    require(samples.read_text().splitlines()==[f"{a} {b}" for a,b in zip(LIBRARIES,SELECTED,strict=True)],
            "Changed RNA library assignment")
    for library,column in zip(LIBRARIES,SELECTED,strict=True):
        lines = [s for s in design.read_text().splitlines() if s.startswith(library+" ")]
        require(all(any(token in s for s in lines) for token in
                    ["!Sample_title = "+column,"Genome_build: hg19","GENCODE v19","DESeq2 size factors"]),
                "Changed RNA processing or identity")
    genes,_,_ = axis(analyses)
    with np.load(atlas) as f, hgnc.open() as stream:
        ensembl = f["ensembl"]
        lookup = mapping(genes,ensembl,csv.DictReader(stream,delimiter="\t"))
    with gzip.open(source,"rt",encoding="utf-8-sig") as stream:
        bank, audit = summarize(csv.reader(stream,delimiter="\t"),manifest["header"],genes,lookup)
    audit.update(axis=len(genes),source_hgnc_ids=len(lookup),missing_id=int((ensembl=="").sum()),
                 nonunique_or_invalid_id=int(np.count_nonzero(ensembl)-len(lookup)))
    with hgnc.open() as stream:
        replay_lookup = remap(genes,ensembl,csv.DictReader(stream,delimiter="\t"))
    require(replay_lookup==lookup,"Discrepant assignment of stable IDs")
    with gzip.open(source,"rt",encoding="utf-8-sig") as stream:
        gap = compare((line.rstrip("\r\n").split("\t") for line in stream),bank,replay_lookup)
    mean = bank["paired_log2fc"].mean(1)
    require(audit["available"]>=1000 and np.array_equal(bank["valid"],np.isfinite(mean)),
            "Insufficient or inconsistent coding support")
    require(all(sha(p)==v for p,v in pins.items()) and all(sha(ROOT/k)==v for k,v in code.items()),
            "Source changed during extraction")
    common = dict(study=667,site="Turku",minutes=[1440],ligand="TGFbeta1",ng_ml=5,
                  source_sha256=SOURCE,hgnc=HGNC,atlas=AXIS,code=code,genes=len(genes),
                  rna_available=audit["available"],coverage=audit,verification_gap=gap,
                  provenance={str(k.relative_to(analyses)):v for k,v in pins.items()},
                  design=dict(program="Karolinska-led induced regulatory human T cells",
                              source="GSE94396",build="hg19 GENCODE v19",treatment="G03_T04",
                              control="G02_T04",samples=dict(zip(SELECTED,LIBRARIES)),
                              replicates=[3,3],assay="Mean paired log2 ratio of normalized counts plus one"))
    for folder in ["inputs","reliability"]:
        out = output/folder
        out.mkdir(parents=True,exist_ok=False)
        path = out/"Turku.npz"
        if folder=="inputs":
            pin = packet(path,genes,mean)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f,**bank)
            with np.load(path) as replay:
                for key,v in bank.items():
                    np.testing.assert_array_equal(replay[key],v)
            pin = sha(path)
        record = out/"Turku.json"
        write_json(record,dict(**common,stage=folder,files={path.name:pin}))
        print(folder,sha(record),pin)
    print(json.dumps(audit,sort_keys=True),gap)


if __name__=="__main__":
    issue(Path(sys.argv[1]),Path(sys.argv[2]))
