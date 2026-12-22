"""Study 656. Reference identifiers and EC-class annotations, no assay values."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from scripts.systems_phosphosites import ROOT, digest, verify

PLAN = "a48c99c9ea84cf5a2d46e188332417ff72d6e566a61ece3b61ef95fe1bac4767"
GRAPH = "49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1"
OVERLAP = "5129b1b2f9519c352c4253d7c22a7c0241325d14e4c2e6a4d3bba841ffc2a1b1"
PUBLIC = {
    "class1.tsv":"a972419f18b0f30c08676c270e019406b6de3a0b4cb33afd7245e1b59c606113",
    "class2.tsv":"8279b68f251adb1be566956076ed9863860249378cc4b26e5fd27038c2aa7326",
    "gross_metadata.json":"3f067ae4bdc7b771966edac9e6a7595ad41058295084462bb5c6c65be1180cca"}
QUERY = "https://rest.uniprot.org/uniprotkb/search?query=%28proteome%3AUP000005640%29%20AND%20%28reviewed%3Atrue%29%20AND%20%28ec%3A2.7.10.*%20OR%20ec%3A2.7.11.*%20OR%20ec%3A2.7.12.*%20OR%20ec%3A3.1.3.16%20OR%20ec%3A3.1.3.48%29&fields=accession%2Cec&format=tsv&size=500"
PRIOR = {"EIF4EBP1","MYC","ATR","GRB2","FOS","MAPK1","MAPK3"}
GROSS = ("CHEK1","JUN","RAF1","GYS1","PDPK1","TSC2","CDK1","ELK1","STAT3","MET")
TOTAL = ("Chk1","","C-Raf","Gys","PDK1","Tuberin","CDK1","","Stat3","")


def match_class(operation,aa,classes):
    compatible = set()
    for ec in classes.split(";"):
        ec = ec.strip()
        if operation==1:
            if ec.startswith(("2.7.11.","2.7.12.")):
                compatible.update("ST")
            if ec.startswith(("2.7.10.","2.7.12.")):
                compatible.add("Y")
        elif operation==-1:
            if ec=="3.1.3.16":
                compatible.update("ST")
            if ec=="3.1.3.48":
                compatible.add("Y")
    return 0 if not compatible else 1 if aa in compatible else -1


def annotate(graph,lookup):
    output = {k:graph[k] for k in ("site","operation","enzyme_gene","enzyme_accession")}
    classes = [lookup.get(k,"") for k in output["enzyme_accession"]]
    residues = graph["residue"][output["site"]]
    ops = output["operation"]
    status = np.array([match_class(op,aa,c) for op,aa,c in zip(ops,residues,classes,strict=True)],np.int8)
    return dict(**output,ec=np.array(classes),compatibility=status,compatible=status>=0,
                kinase_compatible=(ops<0)|(status>=0),strict=status>0)


def load_classes(public):
    lookup = {}
    for page in (1,2):
        header = (public/f"class{page}.headers").read_text().lower().splitlines()
        if ("x-uniprot-release: 2026_04" not in header or "x-total-results: 617" not in header
                or any(s.startswith("link:") and 'rel="next"' in s for s in header)!=(page==1)):
            raise ValueError("Unexpected UniProt release or pagination")
        with (public/f"class{page}.tsv").open() as stream:
            for r in csv.DictReader(stream,delimiter="\t"):
                if not r["Entry"] or r["Entry"] in lookup or not r["EC number"]:
                    raise ValueError("Invalid EC assignments")
                lookup[r["Entry"]] = r["EC number"]
    if len(lookup)!=617:
        raise ValueError("Incomplete EC pages")
    return lookup


def channel(index,gene,label,group,second=-1,total=""):
    early = group.startswith("AScore")
    return dict(site1=index,site2=second,channel=label,gene=gene,stratum=group,total=total,
                prior_gene=not early or gene in PRIOR|{"EGFR"},
                prior_time_target=not early or gene in PRIOR)


def axes(rows,minutes):
    return dict(minutes=np.array(minutes),**{k:np.array([r[k] for r in rows]) for k in rows[0]})


def design(graph,coverage,gross,early):
    site_map = {(acc,aa,int(pos)):i for i,(acc,aa,pos) in
                enumerate(zip(graph["accession"],graph["residue"],graph["position"],strict=True))}
    if len(site_map)!=4937:
        raise ValueError("Nonunique site identities")
    matched = []
    for r in early:
        key = r["accession"],r["residue"],int(r["position"])
        if key in site_map:
            i = site_map[key]
            if graph["genes"][graph["substrate_gene"][i]]!=r["gene"]:
                raise ValueError("Mismatched protein identity")
            label = f"{key[0]}_{key[1]}{key[2]}"
            matched.append((i,r["gene"],label,int(r["localization_stratum"])))
    panels = {}
    for threshold,n in [(60,201),(19,569)]:
        rows = [channel(i,gene,label,"AScore"+str(q)) for i,gene,label,q in sorted(matched) if q>=threshold]
        if len(rows)!=n or len(set(r["site1"] for r in rows))!=n:
            raise ValueError("Unexpected site coverage")
        panels[f"Feng{threshold}"] = axes(rows,[2,4,8,12])
    rows = []
    for j,(gene,total) in enumerate(zip(GROSS,TOTAL,strict=True)):
        ref = coverage["gross"][gene]
        label = ref["antibody"]
        if label not in gross["antibodies"] or (total and total not in gross["antibodies"]):
            raise ValueError("Missing RPPA label")
        # Only the channel and exact residue identity, never activity orientation.
        idx = [site_map[ref["accession"],s[0],int(s[1:])] for s in label.split("_p")[1].split("_")]
        if len(idx)!=(2 if gene=="MET" else 1) or any(
                graph["genes"][graph["substrate_gene"][k]]!=gene for k in idx):
            raise ValueError("Unexpected Gross epitope")
        group = "core" if j<6 else "additional" if j<8 else "exposed"
        rows.append(channel(idx[0],gene,label,group,idx[1] if len(idx)==2 else -1,total))
    panels["Gross"] = axes(rows,[60,240,480,1440,2880])
    return panels


def issue(graph_dir,public,dest):
    verify(ROOT/"docs/systems_site_reference_plan.md",PLAN)
    for name,pin in PUBLIC.items():
        verify(public/name,pin)
    verify(graph_dir/"issued/issued.json",GRAPH)
    info = json.loads((graph_dir/"issued/issued.json").read_bytes())
    graph_path = graph_dir/"issued/graph.npz"
    verify(graph_path,info["files"]["graph.npz"])
    with np.load(graph_path) as f:
        graph = {name:f[name] for name in ("genes","substrate_gene","accession","position","residue",
                                          "site","operation","enzyme_gene","enzyme_accession")}
    # Class compatibility is determined independently of every channel roster.
    classes = annotate(graph,load_classes(public))
    counts = {name:dict(Counter(map(int,classes["compatibility"][classes["operation"]==op])))
              for name,op in [("addition",1),("removal",-1)]}
    verify(graph_dir/"coverage/overlap.json",OVERLAP)
    coverage = json.loads((graph_dir/"coverage/overlap.json").read_bytes())
    verify(graph_dir/"coverage/site_metadata.tsv",coverage["sites_sha256"])
    gross = json.loads((public/"gross_metadata.json").read_bytes())["gross"]
    with (graph_dir/"coverage/site_metadata.tsv").open() as stream:
        panels = design(graph,coverage,gross,csv.DictReader(stream,delimiter="\t"))
    dest.mkdir()
    np.savez_compressed(dest/"classes.npz",**classes)
    exposures = {}
    for name,p in panels.items():
        np.savez_compressed(dest/(name+".npz"),**p)
        exposures[name] = dict(channels=len(p["channel"]),minutes=p["minutes"].tolist(),
                               prior_time_targets=p["channel"][p["prior_time_target"]].tolist(),
                               prior_gene=p["channel"][p["prior_gene"]].tolist())
    info = dict(study=656,plan=PLAN,code=digest(Path(__file__)),graph=GRAPH,overlap=OVERLAP,
                public=PUBLIC,query=QUERY,release="2026_04",classes=counts,exposure=exposures,
                files={f.name:digest(f) for f in sorted(dest.iterdir())})
    path = dest/"issued.json"
    path.write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print(digest(path),counts,info["files"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph_dir","public","dest"):
        parser.add_argument(name,type=Path)
    issue(**vars(parser.parse_args()))
