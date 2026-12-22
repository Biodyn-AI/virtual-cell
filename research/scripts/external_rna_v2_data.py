"""Assemble the four RNA panels using the predeclared source, splits and output genes."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np

FILE = {"source": "K562_gwps_normalized_bulk_01.h5ad", "K562_day6": "K562_essential_normalized_bulk_01.h5ad",
        "RPE1_day7": "rpe1_normalized_bulk_01.h5ad"}
SCREENS = ("K562_day6", "RPE1_day7", "ENCODE_K562", "ENCODE_HepG2")


def held_split(target):
    bucket = int(hashlib.sha256(("RNA2-target-" + target).encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 5 else "validation" if bucket < 7 else "test"


def file_hash(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(folder):
    """Retrieve the author matrices and both ENCODE metadata catalogs; outcome TSVs are staged by split."""
    import requests
    folder.mkdir(exist_ok=True,parents=True)
    metadata=requests.get("https://api.figshare.com/v2/articles/20029387/versions/1",timeout=60)
    metadata.raise_for_status()
    contents=metadata.json()
    (folder/"figshare_metadata.json").write_text(json.dumps(contents,indent=2))
    for f in contents["files"]:
        if f["name"] not in FILE.values():
            continue
        dest=folder/f["name"]
        if dest.exists() and file_hash(dest,"md5")==f["computed_md5"]:
            continue
        with requests.get(f["download_url"],stream=True,timeout=90) as response:
            response.raise_for_status()
            partial=dest.with_suffix(".part")
            with partial.open("wb") as stream:
                for block in response.iter_content(2**20):
                    stream.write(block)
        if file_hash(partial,"md5")!=f["computed_md5"]:
            raise ValueError("Figshare checksum differs: "+f["name"])
        partial.replace(dest)
    for cell in ("K562","HepG2"):
        for typ,fields in (("File",["accession","dataset","href","assembly","file_size","md5sum","file_format",
                                   "lab.title","target.label","status","analysis_step_version.analysis_step.name",
                                   "biological_replicates","genome_annotation"]),
                           ("Experiment",["accession","target.label","lab.title","status"])):
            query={"type":typ,"assay_title":"shRNA RNA-seq","biosample_ontology.term_name":cell,
                   "format":"json","limit":"all","field":fields}
            key="experiments"
            if typ=="File":
                query["output_type"]="differential expression quantifications"
                key="files"
            response=requests.get("https://www.encodeproject.org/search/",params=query,timeout=90)
            response.raise_for_status()
            (folder/f"encode-{key}-{cell}.json").write_text(json.dumps(response.json()["@graph"]))


def axes(path):
    with h5py.File(path) as f:
        rows, groups = defaultdict(list), f["obs/gene_transcript"].asstr()[:]
        counts = f["obs/num_cells_filtered"][:]
        for i, (group, count) in enumerate(zip(groups, counts)):
            parts = group.split("_")
            if len(parts) == 4 and parts[-1].startswith("ENSG") and count >= 20:
                rows[parts[1]].append([i, int(count)])
        ids = f["var/gene_id"].asstr()[:]
        names = f["var/__categories/gene_name"].asstr()[:][f["var/gene_name"][:]]
        genes = {gene: symbol for gene, symbol in zip(ids, names)}
        if len(genes) != len(ids):
            raise ValueError("Duplicate Ensembl IDs")
    return dict(rows), genes


def encode_files(folder, cell):
    files = json.loads((folder/f"encode-files-{cell}.json").read_text())
    experiments = {e["accession"]: e for e in json.loads((folder/f"encode-experiments-{cell}.json").read_text())}
    candidates = defaultdict(list)
    for f in files:
        experiment = experiments.get(f["dataset"].strip("/").split("/")[-1], {})
        pipeline = f["analysis_step_version"]["analysis_step"]["name"]
        if (f.get("status") == "released" and experiment.get("status") == "released"
            and f.get("genome_annotation") == "V19" and f.get("biological_replicates") == [1, 2]
            and experiment.get("lab", {}).get("title") == "Brenton Graveley, UConn"
            and pipeline == "gc-bias-correction-quantification-and-normalization-step-v-1"):
            target = experiment.get("target", {}).get("label")
            if target and f["target"]["label"] == target:
                candidates[target].append({k:f[k] for k in ("accession","href","md5sum","dataset")})
    return {t: sorted(rows, key=lambda r:(r["dataset"], r["accession"]))[0] for t,rows in candidates.items()}


def register(folder, out):
    tables, genes = {}, {}
    for name, fname in FILE.items():
        tables[name], genes[name] = axes(folder/fname)
    for cell in ("K562", "HepG2"):
        tables["ENCODE_"+cell] = encode_files(folder, cell)
    rosters = {k: sorted(set(tables[k]) & set(tables["source"])) for k in SCREENS}
    excluded = set().union(*rosters.values())
    shared = set.intersection(*(set(g) for g in genes.values()))
    allowed = [g for g in shared if len({v[g] for v in genes.values()}) == 1 and genes["source"][g] not in excluded]
    readouts = sorted(sorted(allowed, key=lambda g:hashlib.sha256(("RNA2-gene-"+g).encode()).digest())[:2048])
    registry = dict(targets=rosters, readouts=readouts, symbols=[genes['source'][g] for g in readouts],
                    splits={t:held_split(t) for t in sorted(excluded)}, files=tables, source_md5={},
                    design_sha256=file_hash(Path(__file__).resolve().parents[1]/'docs/external_rna_v2_plan.md'))
    for k,f in FILE.items():
        registry["source_md5"][k] = file_hash(folder/f,"md5")
    out.write_text(json.dumps(registry,sort_keys=True))
    print({k:{s:sum(held_split(t)==s for t in ts) for s in ("train","validation","test")} for k,ts in rosters.items()})


def encode_row(folder, record, readouts):
    import requests
    path = folder/(record["accession"]+".tsv")
    if not path.is_file():
        for attempt in range(4):
            try:
                request = requests.get("https://www.encodeproject.org"+record["href"], timeout=45)
                request.raise_for_status()
                if hashlib.md5(request.content).hexdigest() != record["md5sum"]:
                    raise ValueError("Published checksum mismatch for "+record["accession"])
                path.write_bytes(request.content)
                break
            except (ValueError, requests.RequestException):
                if attempt == 3: raise
                time.sleep(attempt+1)
    if file_hash(path,"md5") != record["md5sum"]:
        raise ValueError("Staged ENCODE file changed")
    values = {}
    with path.open() as stream:
        rows = csv.reader(stream,delimiter="\t")
        header = next(rows)
        pos = header.index("log2FoldChange") + (0 if header[0] == "" else 1)
        for row in rows:
            gene = row[0].split(".")[0]
            if gene in readouts:
                values[gene] = float(row[pos]) if row[pos] not in ("NA","NaN","") else np.nan
    return [values.get(g,np.nan) for g in readouts]


def assemble(folder, registry, which, output, seal=None):
    if which == "test":
        if seal is None:
            raise ValueError("Supply the numeric seal before accessing held expression")
        receipt=json.loads(seal.read_text())
        if set(receipt["forecasts"])!=set(SCREENS) or file_hash(registry)!=receipt["registration_sha256"]:
            raise ValueError("Unexpected registered screens or changed registration")
        for name,record in receipt["forecasts"].items():
            if file_hash(seal.parent/(name+"_forecasts.npz"))!=record["forecast_sha256"]:
                raise ValueError("Missing or changed frozen predictions for "+name)
    reg = json.loads(registry.read_text())
    genes = reg["readouts"]
    output.mkdir(exist_ok=True,parents=True)
    for screen in (["source",*SCREENS] if which == "development" else SCREENS):
        roster = sorted(reg["splits"]) if screen == "source" else reg["targets"][screen]
        targets = [t for t in roster if screen=="source" or ((reg["splits"][t]=="test")==(which=="test"))]
        mapping = reg["files"][screen]
        if screen in FILE:
            with h5py.File(folder/FILE[screen]) as f:
                columns = {g:i for i,g in enumerate(f["var/gene_id"].asstr()[:])}
                select = [columns[g] for g in genes]
                values = []
                for t in targets:
                    rows, weights = zip(*mapping[t])
                    block = np.array([f["X"][i][select] for i in rows])
                    values.append(np.average(block,axis=0,weights=weights))
        else:
            held_out = dict.fromkeys(genes)
            def get(t):return encode_row(folder,mapping[t],held_out)
            with ThreadPoolExecutor(max_workers=6) as pool: values=list(pool.map(get,targets))
        np.savez_compressed(output/f"{screen}.npz",genes=genes,targets=targets,effect=np.array(values,dtype=np.float32))
        print(which,screen,len(targets),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=["fetch","register","development","test"]);cli.add_argument("source",type=Path)
    cli.add_argument("registration",nargs="?",type=Path);cli.add_argument("output",nargs="?",type=Path)
    cli.add_argument("--seal",type=Path)
    a=cli.parse_args()
    if a.operation=="fetch":fetch(a.source)
    elif a.operation=="register":register(a.source,a.registration)
    else:assemble(a.source,a.registration,a.operation,a.output,a.seal)
