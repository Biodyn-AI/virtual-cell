"""Keep the TRAIN-supported H1 response genes and return other coordinates to sampled controls."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest
from competitive_crispri import dump, load
from competitive_luan_de import OriginalCounts, fold, real_mwu
from competitive_population_render import sample_cells


MULTIPLIERS={"half":.5,"unit":1.,"double":2.}


def retain(priority,genes,bounds):
    fraction=np.clip(priority.mean(axis=1,dtype=float),*bounds)
    # A stable gene-name sort supplies a reproducible tie break independent of the H5 ordering.
    lexical=np.argsort(genes,kind="stable")
    ordered=lexical[np.argsort(-priority[:,lexical],axis=1,kind="stable")]
    rank=np.argsort(ordered,axis=1)
    return {name:rank<np.clip(np.rint(fraction[:,None]*len(genes)*value),1,len(genes)).astype(int)
            for name,value in MULTIPLIERS.items()}


def gate(scores):
    baseline=scores["original"]
    eligible=[k for k in MULTIPLIERS if scores[k]["precision"]>baseline["precision"]
              and scores[k]["aggregate"]>=baseline["aggregate"]]
    return max(eligible,key=lambda k:(scores[k]["aggregate"],scores[k]["precision"],-abs(MULTIPLIERS[k]-1))) if eligible else None


def freeze(training,kernel,kernel_seal,joint,joint_seal,output,receipt):
    registered=load(kernel_seal)
    if registered["training_sha256"]!=digest(training) or load(joint_seal)["sha256"]!=digest(joint):
        raise ValueError("Frozen parent model or measured TRAIN source changed")
    with np.load(training) as t, np.load(kernel) as k, np.load(joint) as j:
        genes=j["genes"].tolist()
        if genes!=k["genes"].tolist() or genes!=t["genes"].tolist() or len(t["targets"])!=150:
            raise ValueError("Training, donor and signed25 gene axes differ")
        prevalence=t["significant"].mean(axis=1)
        bounds=np.quantile(prevalence,[.1,.9]);masks={"genes":j["genes"],"bounds":bounds}
        for split in ("validation","test"):
            key=split+"_rank_kernel";scores=k[key]
            if sha256(scores.tobytes()).hexdigest()!=registered["arrays"][key] or not np.array_equal(k[split+"_targets"],j[split+"_targets"]):
                raise ValueError("Original TRAIN-only kernel priorities or intervention axis changed")
            masks[split+"_targets"]=k[split+"_targets"]
            for name,v in retain(scores,genes,bounds).items():masks[split+"_"+name]=v
    np.savez_compressed(output,**masks)
    dump(receipt,dict(freeze_sha256=digest(output),joint_sha256=digest(joint),kernel_sha256=digest(kernel),
                      training_sha256=digest(training),training_prevalence=prevalence.tolist(),
                      bounds=bounds.tolist(),multipliers=MULTIPLIERS))


def null_cells(split,joint,ranges,out):
    with np.load(joint) as j:
        genes=j["genes"].tolist();targets=j[split+"_targets"].tolist();counts=j[split+"_counts"]
    controls=OriginalCounts(ranges,"train",[],genes);size=len(controls.labels)
    if size!=38176:raise ValueError("Wrong original H1 controls")
    draws=sample_cells(targets,counts,size,split)
    # Identical source cell IDs are used in every readout and in the signed25 parent.
    positions=np.r_[np.arange(size),np.concatenate(draws)]
    labels=np.repeat(np.arange(len(targets)+1),np.r_[size,counts]).astype(np.int32)
    bounds=size+np.r_[0,counts.cumsum()]
    shape=(len(targets),len(genes));p=np.empty(shape);fc=np.empty(shape,np.float32);mean=np.empty(shape)
    for start in range(0,len(genes),64):
        end=min(start+64,len(genes));cols=slice(start,end)
        ref=controls.normalized(start,end,53912.)
        sampled=np.ascontiguousarray(ref[:,positions])
        p[:,cols]=real_mwu(sampled,labels)
        observed=np.stack([sampled[:,lo:hi].mean(axis=1,dtype=np.float32) for lo,hi in zip(bounds[:-1],bounds[1:])])
        mean[:,cols]=np.stack([sampled[:,lo:hi].mean(axis=1,dtype=np.float64) for lo,hi in zip(bounds[:-1],bounds[1:])])
        fc[:,cols]=fold(observed,ref.mean(axis=1))
        if start%4096==0:print(split,end,flush=True)
    np.savez_compressed(out,targets=np.array(targets),genes=np.array(genes),p=p,fc=fc,mean=mean,counts=counts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__); sub=cli.add_subparsers(dest="stage",required=True)
    for name,fields in (("freeze",("training","kernel","kernel_seal","joint","joint_seal","output","receipt")),
                        ("null",("split","joint","ranges","out"))):
        p=sub.add_parser(name)
        for f in fields:p.add_argument(f,type=str if f=="split" else Path)
    args=vars(cli.parse_args());{"freeze":freeze,"null":null_cells}[args.pop("stage")](**args)
