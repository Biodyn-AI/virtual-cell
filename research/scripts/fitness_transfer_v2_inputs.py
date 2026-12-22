"""Build the unblinded development inputs and, separately, the sequestered fitness truth."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


def held_tissues(tissues):
    def key(tissue):
        return hashlib.sha256(("fitness-transport-v1:" + tissue).encode()).hexdigest()
    return set(sorted(set(tissues), key=key)[::3])


def enzyme_supply(root, genes, tpm):
    """Maximum transcript share on a fully mapped interchangeable-enzyme reaction."""
    index = {g: i for i, g in enumerate(genes)}
    products = {}
    for gene in root.findall(".//{*}geneProduct"):
        attr = {k.split("}")[-1]: v for k, v in gene.attrib.items()}
        products[attr["id"]] = attr["name"]
    rules = set()
    for rule in root.findall(".//{*}geneProductAssociation"):
        if len(rule) != 1 or rule[0].tag.split("}")[-1] != "or":
            continue
        parts = list(rule[0])
        if not all(p.tag.split("}")[-1] == "geneProductRef" for p in parts):
            continue
        symbols = {products[next(v for k, v in p.attrib.items() if k.split("}")[-1] == "geneProduct")]
                   for p in parts}
        if len(symbols) > 1 and symbols <= index.keys():
            rules.add(tuple(sorted(index[g] for g in symbols)))
    share = np.zeros_like(tpm)
    mask = np.zeros(len(genes), dtype=bool)
    for rule in sorted(rules):
        ix = list(rule)
        capacity = tpm[:, ix]
        share[:, ix] = np.maximum(share[:, ix], capacity / (1 + capacity.sum(axis=1, keepdims=True)))
        mask[ix] = True
    return share, mask


def read_scores(path, cells):
    frame = pd.read_csv(path, usecols=["gene", *cells], index_col="gene")
    if frame.index.has_duplicates:
        raise ValueError("Ambiguous screen gene labels")
    return frame[cells]


def prepare(folder, archive, deletion):
    with (folder/"sanger.csv").open() as f:
        cells = next(csv.reader(f))[1:]
    meta = pd.read_csv(folder/"models.csv", keep_default_na=False)
    key = lambda x: re.sub("[^A-Z0-9]", "", x.upper())
    meta = meta[meta.model_type == "Cell Line"].copy()
    meta.index = meta.model_name.map(key)
    with gzip.open(folder/"expression.csv.gz", "rt") as f:
        rows=csv.reader(f)
        model_ids, _, assays = [next(rows) for _ in range(3)]
    models = {c: meta.loc[key(c)] for c in cells if (meta.index == key(c)).sum() == 1}
    cells = [c for c in cells if c in models and models[c].model_id in model_ids]
    cols = [model_ids.index(models[c].model_id) for c in cells]
    t = pd.read_csv(folder/"expression.csv.gz", skiprows=4, header=None, usecols=[0,*cols])
    t = t.set_index(0)[cols]
    t = t.loc[t.index.notna() & ~t.index.duplicated(keep=False)]
    with np.errstate(over="raise"):
        totals=(np.exp2(t)-1).sum()
    if not totals.between(7e5,1.1e6).all():
        raise ValueError("Unexpected full-axis restored TPM totals: "+str(totals.describe()))
    tissues = np.array([models[c].tissue for c in cells])
    patients = np.array([models[c].patient_id for c in cells])
    test=np.isin(tissues,list(held_tissues(tissues)))
    if set(patients[test]).intersection(patients[~test]) or "" in patients:
        raise ValueError("Unresolved patient overlap")
    cells=np.array(cells)
    source=read_scores(folder/"sanger.csv",cells.tolist())
    processed=pd.read_csv(folder/"sanger_processed.csv",index_col=0)[cells.tolist()]
    if processed.index.has_duplicates:
        raise ValueError("Ambiguous processed screen gene labels")
    # Never parse a held target column in this operation.
    dev=read_scores(folder/"broad.csv",cells[~test].tolist())
    genes=sorted(set(t.dropna().index) & set(source.dropna().index) & set(processed.dropna().index) & set(dev.dropna().index))
    rna=t.loc[genes].to_numpy(dtype=float).T
    with tarfile.open(archive) as a:
        xml=a.extractfile("artifacts/metabolism/human2.xml").read()
    share, rule= enzyme_supply(ET.fromstring(xml),genes,np.exp2(rna)-1)
    with gzip.open(deletion, "rt") as f:
        metabolic={g["name"] for g in json.load(f)["genes"].values()}
    np.savez_compressed(folder/"inputs.npz",genes=np.array(genes),cells=cells,tissues=tissues,patients=patients,
        development=~test,expr=(rna*np.log(2)).astype('f4'),enzyme=share.astype('f4'),enzyme_mask=rule,
        metabolic=np.isin(genes,list(metabolic)),paired=source.loc[genes].to_numpy(dtype='f4').T,
        processed=processed.loc[genes].to_numpy(dtype='f4').T, dev=dev.loc[genes].to_numpy(dtype='f4').T)
    (folder/"coverage.json").write_text(json.dumps(dict(cells=len(cells),genes=len(genes),test=cells[test].tolist(),
        tissues={s:int(sum(s==tissues)) for s in sorted(set(tissues))},test_tissues=sorted(set(tissues[test])),
        metabolic_genes=int(np.isin(genes,list(metabolic)).sum()),or_genes=int(rule.sum()),
        tpm_sums=[float(totals.min()),float(totals.max())],human2_xml_sha256=hashlib.sha256(xml).hexdigest(),
        cell_sources={c:assays[i] for c,i in zip(cells,cols)}),indent=2)+"\n")


def unblind(folder, seal):
    lock=json.loads(seal.read_text())
    for name,h in lock['files'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Frozen bank or inputs changed")
    with np.load(folder/"inputs.npz",allow_pickle=False) as d:
        cells=d["cells"][~d["development"]].tolist()
        y=read_scores(folder/"broad.csv",cells).loc[d["genes"]].to_numpy(dtype=float).T
    if not np.isfinite(y).all():
        raise ValueError("Missing held values require a documented panel decision")
    np.save(folder/"held.npy",y)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='op',required=True)
    build=sub.add_parser("prepare")
    for key in ("folder","archive","deletion"): build.add_argument(key,type=Path)
    hold=sub.add_parser("unblind")
    for key in ("folder","seal"): hold.add_argument(key,type=Path)
    args=p.parse_args()
    if args.op=="prepare":prepare(args.folder,args.archive,args.deletion)
    else:unblind(args.folder,args.seal)
