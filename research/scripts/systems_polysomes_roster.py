"""Compile study 705 technical masks and 696 source covariates without receiving data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


PLAN="c8fd52f05b0b21b1b24be92a082f92e0c84e27a33c03adb2718d64cbf3620be1"
PINS={
    "metadata":"28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264",
    "684":"283461879937bc553cd2e67e52342ecd2ecac93a501916706866d13ba514b74f",
    "688":"1215a3340ca77e73bed1cbeb6a835f33378cb0d95977526af5fd171eb4c78669",
    "702":"950a2556dabec5fda7726c9f3ed3e9d905aed4e7e9388da8ed5fb1aaa8357436"
}
COLUMNS=("support","source_complete","log2_length","d","loading","latent","occupancy",
         "center_rna","center_footprint","center_te","center_author_te","ridge","trees")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(condition):
    if not condition:
        raise ValueError("Source or technical roster mismatch")


def features(genes,source,diagnostics,forecast):
    require(np.array_equal(genes,source["genes"]) and np.array_equal(genes,forecast["genes"]))
    for label,expected in (("replicates",["A","B"]),("minutes",[30,60,90]),("arms",["PBS","EGF"])):
        require(np.array_equal(source[label],expected))
    te=source["te_by_rep"]
    require(te.shape==(2,3,len(genes)))
    finite=np.isfinite(te)
    support=finite.any(axis=(0,1))
    require(np.array_equal(support,diagnostics["support"]))
    length=diagnostics["lengths"]
    require((length>0).all())
    density=diagnostics["d"]
    labels=forecast["names"].tolist()
    values=forecast["predictions"]
    require(np.array_equal(forecast["minutes"],[40]) and len(set(labels))==len(labels)
            and set(COLUMNS[6:]).issubset(labels) and values.shape==(len(labels),len(genes),1))
    columns=[support,finite.all(axis=(0,1)),np.log2(length),np.where(np.isfinite(density),density,0.),
             diagnostics["loading"],diagnostics["latent"]]
    columns.extend(values[labels.index(key),:,0] for key in COLUMNS[6:])
    bio=np.stack(columns,axis=1).astype(np.float64,copy=False)
    require(bio.shape==(len(genes),13) and np.isfinite(bio).all())
    return bio


def cohorts(genes,trento,brown):
    masks={}
    for site,design in (("trento",trento),("brown",brown)):
        require(np.array_equal(genes,design["genes"]))
        counts=design["count"]
        require(counts.shape==genes.shape and counts.dtype.kind in "iu" and (counts>=0).all())
        masks[site]=counts>0
    return dict(**masks,common=masks["trento"] & masks["brown"])


def issue(home):
    require(sha(home/"plan.md")==PLAN)
    root=home.parent
    axis=root/"2026-12-18-systems-phosphosites"/"public"/"metadata.npz"
    require(sha(axis)==PINS["metadata"])
    with np.load(axis) as m:
        genes=m["genes"]
        chromosome=m["chromosome"]
    require(len(genes)==19301 and np.array_equal(genes,np.unique(genes)) and chromosome.shape==genes.shape)
    incoming={}
    for study,tag in (("684","translation-prior"),("688","polysomes"),("702","polysomes-platform")):
        folder=root/("2026-12-18-systems-"+tag)/"issued"
        require(sha(folder/"issued.json")==PINS[study])
        receipt=json.loads((folder/"issued.json").read_text())
        if study=="702":
            entries={key+".npz":meta["sha256"] for key,meta in receipt["sites"].items()}
        else:
            entries=receipt["files"]
        if study=="688":
            require(receipt["inputs"]["source"]==PINS["684"])
        for name,pin in entries.items():
            require(sha(folder/name)==pin)
            incoming[name]=folder/name
    with np.load(incoming["prior.npz"]) as source, np.load(incoming["diagnostics.npz"]) as diag, \
         np.load(incoming["forecast.npz"]) as forecast:
        bio=features(genes,source,diag,forecast)
    with np.load(incoming["Trento.npz"]) as trento,np.load(incoming["Brown.npz"]) as brown:
        masks=cohorts(genes,trento,brown)
    counts={k:int(mask.sum()) for k,mask in masks.items()}
    require(counts=={"trento":17561,"brown":16945,"common":16150})
    out=home/"issued"
    out.mkdir()
    with (out/"roster.npz").open("xb") as f:
        np.savez_compressed(f,genes=genes,chromosome=chromosome,**masks,bio=bio,bio_names=np.array(COLUMNS))
    record=dict(study=705,plan=PLAN,code=sha(Path(__file__)),parents=PINS,
                files={"roster.npz":sha(out/"roster.npz")},genes=len(genes),primary="common",
                masks=counts,bio_names=COLUMNS,roles="chromosome for splitting and inference only",
                groups={k:Counter(chromosome[mask].tolist())
                        for k,mask in masks.items()})
    with (out/"issued.json").open("x") as f:
        json.dump(record,f,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    issue(parser.parse_args().folder)
