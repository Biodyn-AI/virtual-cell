"""Study 733. Recover pre-24 h RNA histories only, including the 712 endpoint check."""
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from scripts import systems_protein_transfer_inputs as views
from scripts import systems_tgfb_reference as atlas
from scripts import systems_turku as immune
from scripts.systems_protein_transfer_inputs import digest, require


PLAN = "9017b6400bf53db2666d00f8fdd4339e5fa90b02bfa4b551dc9f1ffc7cb2a298"
PUBLIC = "c444526c3b183a4cb3f79b3237479adca0aeadb3aba910076cce03bb0189c9fd"
MINUTES = {"Boston":[240,1440], "EMBL":[5,60,720,1440], "Turku":[120,360,1440]}
CODE = ["scripts/systems_"+k+".py" for k in ("rna_history","protein_transfer_inputs",
                                             "tgfb_reference","protein_reference","turku")]


def boston(rows):
    annotations = {}
    for fields in rows:
        if fields and fields[0] in ("!Sample_title","!Sample_geo_accession"):
            annotations[fields[0]] = fields[1:]
        if fields and fields[0]=="ID_REF":
            break
    else:
        raise ValueError("Missing RNA matrix")
    expected = [f"GSM{i}" for i in range(5825078,5825088)]
    require(annotations["!Sample_geo_accession"]==fields[1:]==expected and
            annotations["!Sample_title"][:3]==["Untreated_Control","TGF_4_hours","TGF_day_1"],
            "Unexpected reference or treatment arm")
    for fields in rows:
        if fields==["!series_matrix_table_end"]:
            return
        if re.fullmatch("[0-9]+_at",fields[0]):
            yield fields[0][:-3],[float(fields[j])-float(fields[1]) for j in (2,3)]
    raise ValueError("Truncated matrix")


def embl(workbook):
    """Gate on column A alone before reading time. Never interpret non-RNA IDs or values."""
    clocks = {k:[] for k in atlas.TIMES[:4]}
    columns = [re.compile(rb'<c r="'+k+rb'[0-9]+"[^>]*><v>([^<>]*)</v>') for k in b"A B C D E".split()]
    modality, feature, time, effect, _ = columns
    with ZipFile(workbook) as book:
        words = atlas.strings(book)
        accepted = [str(i).encode() for i,w in enumerate(words) if w.lower() in ("rna","transcriptomics")]
        require(len(accepted)==1,"Ambiguous RNA vocabulary")
        with book.open("xl/worksheets/sheet2.xml") as stream:
            rows = atlas.fragments(stream)
            header = next(rows)
            require([words[int(col.search(header)[1])] for col in columns]
                    ==["modality","feature_id","time","logFC","adj.P.Val"],"Unexpected schema")
            for row in rows:
                if modality.search(row)[1]!=accepted[0]:
                    continue
                clock = words[int(time.search(row)[1])].lower().replace(" ","")
                if clock=="5min":
                    clock = "0.08h"
                require(clock in atlas.TIMES,"Unregistered clock")
                if clock not in clocks:
                    continue
                gene = words[int(feature.search(row)[1])].strip()
                match = effect.search(row)
                if match:
                    tag = match[0].split(b">",1)[0]
                    require(b' t="' not in tag or b' t="n"' in tag,"Non-numeric logFC")
                clocks[clock].append((gene,float(match[1]) if match else np.nan))
    features = [Counter(g for g,_ in records) for records in clocks.values()]
    require(features[0] and all(s==features[0] for s in features),"Changed RNA feature set")
    return list(clocks.values())


def turku(rows,expected,lookup,size):
    header = next(rows)
    require(expected==header and len(set(header))==len(header) and header[0]=="EnsemblID",
            "Wrong library labels")
    cols = [header.index(f"G0{g}_T0{t}_{s}") for t in (2,3,4) for g in (2,3) for s in "ABD"]
    counts = np.full((size,3,2,3),np.nan)
    seen = np.zeros(size,bool)
    for row in rows:
        require(len(row)==len(header),"Incomplete input record")
        gene = re.fullmatch(r"(ENSG\d{11})(?:\.\d+)?",row[0])
        if gene is None or gene[1] not in lookup:
            continue
        i = lookup[gene[1]]
        if seen[i]:
            counts[i] = np.nan
            continue
        seen[i] = True
        selected = np.array([np.nan if row[j] in ("","NA") else float(row[j]) for j in cols])
        require(not (selected<0).any(),"Negative normalized count")
        selected[~np.isfinite(selected)] = np.nan
        counts[i] = selected.reshape(3,2,3)
    return (np.log2(1.+counts[:,:,1])-np.log2(1.+counts[:,:,0])).mean(2)


def validate(packet,public,site):
    values = packet["log2fc"]
    require(set(packet)=={"genes","minutes","log2fc","valid"} and
            np.array_equal(packet["genes"],public["genes"]) and
            np.array_equal(packet["minutes"],MINUTES[site]) and
            values.shape==(len(public["genes"]),len(MINUTES[site])) and
            values.dtype==np.float64 and not np.isinf(values).any() and
            np.array_equal(packet["valid"],np.isfinite(values)) and
            np.array_equal(values[:,-1],public["rna"],equal_nan=True),
            "RNA timing, identity, missingness or 24-hour measure differs")


def guard(root,allowed):
    whitelist = {p.resolve() for p in allowed}
    def audit(event,args):
        if event=="open" and isinstance(args[0],(bytes,str,os.PathLike)):
            file = Path(os.fsdecode(args[0])).resolve()
            if file not in whitelist and (file.is_relative_to(root) or
                    file.suffix in (".xlsx",".npz",".gz",".raw") or "score_only" in file.parts):
                raise PermissionError("Unregistered assay or packet")
    return audit


def sources(base):
    return {
        "Boston":(base/"2026-11-30-smad-transfer-v2/donors/GSE193985_series_matrix.txt.gz",atlas.BOSTON),
        "EMBL":(base/"2026-12-18-systems-tgfb-reference/private/EMBL_EV1.xlsx",atlas.EV1),
        "Turku":(base/"2026-12-18-systems-turku/source"/immune.FILE,immune.SOURCE),
        "headers":(base/"2026-12-18-systems-protein-extension/turku_rna_header.json",immune.HEAD),
        "HGNC":(base/"2026-12-18-systems-cell/sources/hgnc_complete_set.txt",atlas.HGNC),
        "axis":(base/"2026-12-18-systems-atlas/issued/metadata.npz",atlas.AXIS),
    }


def setup(base,outputs):
    specs = sources(base)
    public = base/"2026-12-18-systems-protein-transfer-inputs"
    allowed = [public/"issued.json",*(public/"inputs"/(site+".npz") for site in MINUTES),
               *(pair[0] for pair in specs.values()),*outputs]
    sys.addaudithook(guard(base,allowed))
    return {k:views._verify(p,pin) for k,(p,pin) in specs.items()},views.rna_views(public,PUBLIC)


def histories(base,paths):
    genes,symbols,ids = atlas.axis(base)
    with gzip.open(paths["Boston"],"rt") as f:
        rows = list(boston(csv.reader(f,delimiter="\t")))
        yield "Boston",np.column_stack([atlas.align(genes,ids,((k,v[j]) for k,v in rows)) for j in (0,1)])
    yield "EMBL",np.column_stack([atlas.align(genes,symbols,r) for r in embl(paths["EMBL"])])
    with np.load(paths["axis"]) as meta, paths["HGNC"].open() as stream:
        lookup = immune.mapping(genes,meta["ensembl"],csv.DictReader(stream,delimiter="\t"))
    with gzip.open(paths["Turku"],"rt",encoding="utf-8-sig") as f:
        header = json.loads(paths["headers"].read_bytes())["header"]
        yield "Turku",turku(csv.reader(f,delimiter="\t"),header,lookup,len(genes))


def issue(root):
    base = root.parent
    plan = "docs/repeat_systems_rna_history_plan.md"
    require(digest(root/"plan.md")==digest(atlas.ROOT/plan)==PLAN,"Changed plan")
    out = root/"issued"
    outputs = [out/"issued.json",*(out/(k+".npz") for k in MINUTES)]
    paths,public = setup(base,outputs)
    report = dict(study=733,plan=PLAN,public=PUBLIC,minutes=MINUTES,files={},valid={},
                  inputs={k:[str(p.relative_to(base)),v] for k,(p,v) in sources(base).items()},
                  code={k:digest(atlas.ROOT/k) for k in CODE})
    out.mkdir()
    for site,values in histories(base,paths):
        packet = dict(genes=public[site]["genes"],minutes=np.array(MINUTES[site]),
                      log2fc=values,valid=np.isfinite(values))
        validate(packet,public[site],site)
        path = out/(site+".npz")
        report["files"][path.name] = views._save(path,packet)
        report["valid"][site] = packet["valid"].sum(0).tolist()
        print(site,report["valid"][site],flush=True)
    require(set(report["valid"])==set(MINUTES),"Missing RNA history")
    views._write(outputs[0],report)


if __name__=="__main__":
    issue(Path(sys.argv[1]).resolve())
