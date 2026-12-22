"""Evaluate fixed mean-expression effects with the historical Cell-Eval discrimination function."""
import argparse
import ast
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import sklearn.metrics as skm

from competitive_arc_reference_source import CachedFile,GENERATION,CRC,SOURCES
from competitive_crispri import dump,load


def sum_profiles(out,values,columns,ptr,labels,totals,median,control_code=None,control_sq=None):
    lengths=np.diff(ptr)
    # Scanpy normalizes each cell to the median library size, then takes its log1p.
    normalized=values.astype(np.float32)/np.repeat((totals/median).astype(np.float32),lengths)
    normlog=np.log1p(normalized)
    keys=np.repeat(labels.astype(np.int64),lengths)*out.shape[1]+columns
    flat=np.bincount(keys,weights=normlog,minlength=out.size)
    out+=flat.reshape(out.shape)
    if control_sq is not None:
        is_control=np.repeat(labels==control_code,lengths)
        control_sq+=np.bincount(columns[is_control],weights=normlog[is_control].astype(float)**2,minlength=len(control_sq))


def aggregate(cache,out,split="test"):
    # Read two complete CSR passes with bounded RAM, without materializing dense single cells.
    _,size,generation,crc=SOURCES[split]
    with h5py.File(CachedFile(cache,split),"r",rdcc_nbytes=4*1024**2) as h:
        ptr=h['X/indptr'][:].astype(np.int64)
        values=h['X/data'];cols=h['X/indices'];obs=h['obs/target_gene']
        labels=obs['categories'].asstr()[:].astype(str);codes=obs['codes'][:].astype(int)
        genes=h['var/_index'].asstr()[:].astype(str)
        n_groups={"train":151,"validation":51,"test":101}
        if min(codes)<0 or len(labels)!=n_groups[split] or len(genes)!=18080 or (split=="test" and len(codes)!=170846):
            raise ValueError("Unexpected original H1 evaluation axes")
        if not np.all(np.diff(ptr)>0) or not np.array_equal(h['X'].attrs['shape'],[len(codes),len(genes)]):
            raise ValueError("Unsupported empty cells or HDF5 layout")
        totals=np.zeros(len(codes),np.float32)
        stride=1024
        output=np.zeros((len(labels),len(genes)),np.float64)
        control_code=labels.tolist().index("non-targeting")
        control_sq=np.zeros(len(genes),dtype=float) if split=="train" else None
        for phase in range(2):
            for lo in range(0,len(codes),stride):
                hi=min(lo+stride,len(codes));L,H=ptr[lo],ptr[hi]
                data=values[L:H];local=ptr[lo:hi+1]-L
                if phase==0:
                    if np.any(data<0) or np.any(data!=np.floor(data)):raise ValueError("Unexpected raw counts")
                    totals[lo:hi]=np.add.reduceat(data,local[:-1])
                else:
                    sum_profiles(output,data,cols[L:H],local,codes[lo:hi],totals[lo:hi],median,control_code,control_sq)
            if phase==0:median=float(np.median(totals[totals>0]))
            print("Completed raw matrix pass",phase+1,flush=True)
    n=np.bincount(codes)
    moments={}
    if control_sq is not None:
        control_mean=output[control_code]/n[control_code]
        moments["control_sd"]=np.sqrt(np.maximum(0,control_sq/n[control_code]-control_mean**2))
    np.savez_compressed(out,mean=output/n[:,None],groups=labels,genes=genes,n=n,median=np.array(median),
                        crc32c=np.array(crc),generation=np.array(generation),source_size=size,**moments)


class Bulk:
    def __init__(self,true,pred):
        self.true=true;self.pred=pred

    def perturbation_effect(self,which,abs=False):
        if abs:raise ValueError("The measured PDS uses signed effects")
        return self.true if which=="real" else self.pred


class Profiles:
    def __init__(self,truth,pred,targets,genes):
        self.perts=np.array(targets);self.genes=np.array(genes)
        self.effects=[Bulk(a,b) for a,b in zip(truth,pred)]

    def iter_bulk_arrays(self,embed_key=None):
        if embed_key is not None:raise ValueError("Expression-space evaluation has no embedding")
        return iter(self.effects)


def published(source):
    with ZipFile(source) as archive:
        path=next(n for n in archive.namelist() if n.endswith("/src/cell_eval/metrics/_anndata.py"))
        text=archive.read(path)
    digest=hashlib.sha256(text).hexdigest()
    if digest!="fa0a450ba486ac5c77e93aa383038cf723b6d2b4368e42f9b61add52220bf7d8":raise ValueError("Historical source checksum mismatch")
    # Compile the original function as written. The adapter implements the exact sufficient-statistic API.
    function=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=="discrimination_score")
    module=ast.Module(body=[function],type_ignores=[])
    scope={"np":np,"skm":skm,"PerturbationAnndataPair":Profiles}
    exec(compile(module,path,"exec"),scope)
    return scope["discrimination_score"]


def compare_ranks(scores, reference):
    """Bootstrap paired queries, conditional on the fixed candidate truth panel."""
    if set(scores) != set(reference):
        raise ValueError("Ranking methods covered different targets")
    differences = np.array([scores[t]-reference[t] for t in sorted(scores)])
    draws = np.random.default_rng(32742).choice(differences, (10000, len(differences)))
    return dict(mean_difference=float(differences.mean()), wins=int(np.sum(differences>0)),
                ties=int(np.sum(differences==0)),
                difference_ci95=np.quantile(draws.mean(axis=1), [.025,.975]).tolist())


def floor_delta(delta, control):
    floored = np.maximum(delta, -control)
    return floored, int(np.count_nonzero(delta < -control))


def score(raw,truthfile,bankfile,referencefile,out):
    manifest=load(raw/"axis.json.gz");genes=manifest["genes"]
    with (raw/"pert_counts_Test.csv").open() as stream:official=list(csv.DictReader(stream))
    targets=[r["target_gene"] for r in official];idx=np.argsort(targets);symbols=np.array(targets)[idx]
    norm=np.load(truthfile);raw_genes=norm["genes"].tolist()
    if len(set(raw_genes))!=len(genes) or set(raw_genes)!=set(genes):raise ValueError("Original H1 readout differs")
    gene_order={g:i for i,g in enumerate(raw_genes)}
    original={name:vec[[gene_order[g] for g in genes]] for name,vec in zip(norm["groups"],norm["mean"])}
    control=set(original)-set(targets)
    if len(control)!=1:raise ValueError("Unrecognized control assignment")
    ntc=control.pop()
    counts=dict(zip(norm["groups"].tolist(),norm["n"].tolist()))
    if not all(counts[r["target_gene"]]==int(r["n_cells"]) for r in official):raise ValueError("Test cell counts differ")
    truth=np.stack([original[t]-original[ntc] for t in symbols])
    if hashlib.sha256(bankfile.read_bytes()).hexdigest()!="52e2d651e1dae59bb5ce24bda831ed01c2ea7e3398a62b2da6cc1638858a81d2":
        raise ValueError("Expected original frozen conditional bank")
    with np.load(bankfile) as b,np.load(referencefile) as l:
        if l["targets"].tolist()!=targets or l["genes"].tolist()!=genes:raise ValueError("Comparator axis mismatch")
        methods={"selected_scaled":b["selected_scaled"][idx],"liu_linear_other_150":l["profiles"][idx]}
    methods["zero"]=np.zeros_like(truth)
    with np.load(raw/"project_frozen.npz") as model:
        indices={g:i for i,g in enumerate(manifest["targets"])}
        methods["zero_H1_donor_mean"]=model["effect"][[indices[g] for g in symbols]]
    pds=published(raw/"arc_cell_eval_066.zip")
    scores={}
    oracle=pds(Profiles(truth,truth,symbols,genes),metric="l1",exclude_target_gene=True)
    if min(oracle.values())!=1.:raise ValueError("Measured query failed to retrieve its own measured identity")
    for name,delta in methods.items():
        if delta.shape!=truth.shape or not np.isfinite(delta).all():raise ValueError("Invalid frozen delta matrix")
        per=pds(Profiles(truth,delta,symbols,genes),metric="l1",exclude_target_gene=True)
        floored,n_changed=floor_delta(delta,original[ntc])
        sensitivity=pds(Profiles(truth,floored,symbols,genes),metric="l1",exclude_target_gene=True) if n_changed else per
        scores[name]=dict(mean_PDS=float(np.mean(list(per.values()))),per_target=per,
                          control_floored_PDS=float(np.mean(list(sensitivity.values()))),
                          control_floored_n_entries=n_changed,control_floored_per_target=sensitivity)
    paired={name:compare_ranks(scores["selected_scaled"]["per_target"],s["per_target"])
            for name,s in scores.items() if name!="selected_scaled"}
    dump(out,dict(scores=scores,conditional_paired=paired,measured_self_retrieval=min(oracle.values()),
                  control_cells=int(counts[ntc]),perturbed_cells=sum(int(r["n_cells"]) for r in official),
                  n_genes=len(genes),n_targets=len(targets),real_file_median=float(norm["median"]),source_generation=GENERATION,
                  source_crc32c=CRC,conditioned_bank_sha256=hashlib.sha256(bankfile.read_bytes()).hexdigest()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for m,args in (("aggregate",("cache","out")),("score",("raw","truthfile","bankfile","referencefile","out"))):
        p=sub.add_parser(m)
        for k in args:p.add_argument(k,type=Path)
        if m=="aggregate":p.add_argument("--split",choices=SOURCES,default="test")
    a=vars(cli.parse_args());m=a.pop("mode");{"aggregate":aggregate,"score":score}[m](**a)
