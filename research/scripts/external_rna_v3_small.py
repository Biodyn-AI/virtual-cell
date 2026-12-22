"""Calibrate differences between perturbations and freeze a new seven-factor screen."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
from external_rna_v2 import identity_statistics, row_error, paired_interval, sha
from external_rna_v3 import fit_forecasts, robust_amplitudes

SOURCES=("raw","v2","ridge","liu_bilinear")
PRIMARY="contrast_pool"
PREFIX="GSM2406675_10X001_"


def contrast_bank(train, y, centered):
    left,right=np.triu_indices(len(y),1)
    for name,channels in [(PRIMARY,("raw","v2","ridge")),*(("contrast_"+k,(k,)) for k in SOURCES)]:
        differences=np.stack([train[k][left]-train[k][right] for k in channels],axis=-1)
        beta=robust_amplitudes(differences,y[left]-y[right])
        pred=np.stack([centered[k] for k in channels],axis=-1) @ beta
        yield name,beta,pred


def contrast_forecasts(train, y, centered_query):
    gains=np.array([1/16,0.125,0.25,0.5,0.75,1.,1.25,1.5])
    losses={}
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        left={k:v[keep] for k,v in train.items()}
        q={k:v[i:i+1]-left[k].mean(0) for k,v in train.items()}
        target=y[i]-y[keep].mean(0)
        for name,_,pred in contrast_bank(left,y[keep],q):
            loss=np.abs(pred*gains[:,None]-target).mean(1)
            losses[name]=losses.get(name,0.)+loss
    cfg,predictions={},{}
    for name,beta,pred in contrast_bank(train,y,centered_query):
        gain=gains[np.argmin(losses[name])]
        cfg[name]=dict(gain=float(gain),coefficients=beta.tolist())
        predictions[name]=gain*pred
    return cfg,predictions


def simple_and_pilot(train,y,q,roster):
    cfg,preds=fit_forecasts(train,y,q)
    cfg2,extra=contrast_forecasts(train,y,{k:q[k]-roster[k].mean(0) for k in SOURCES})
    preds.update(extra)
    for k in SOURCES:preds[k+"_sixteenth"]=q[k]/16
    return {"contrast":cfg2,"original_pilot":cfg},preds


def metadata(folder):
    with gzip.open(folder/(PREFIX+"cell_identities.csv.gz"),"rt") as stream:
        labels={r["cell BC"]:r["guide identity"].split("_")[0] for r in csv.DictReader(stream)
                if r["good coverage"].upper()=="TRUE" and r["number of cells"]=="1" and r["guide identity"].count("_")==1}
    with gzip.open(folder/(PREFIX+"genes.tsv.gz"),"rt") as stream:feature=list(csv.reader(stream,delimiter="\t"))
    with gzip.open(folder/(PREFIX+"barcodes.tsv.gz"),"rt") as stream:cells=[l.strip() for l in stream]
    return labels,feature,cells


def prepare(folder,prior):
    from collections import Counter
    from external_rna_v3_data import historical_bank
    labels,feature,cells=metadata(folder)
    control="62(mod)";present=set(cells)
    counts=Counter(t for barcode,t in labels.items() if barcode in present)
    reg=json.loads((prior/"registration.json").read_text())
    targets=sorted(t for t,n in counts.items() if t!=control and n>=20 and t in reg["files"]["source"])
    genes,views,pred,bilinear=historical_bank(prior,targets,reg)
    if len(targets)!=7 or any(t in reg["files"]["K562_day6"] for t in targets):
        raise ValueError("Prospective seven-factor design mismatches historical panel")
    recipient={"raw":views["source"],"day6":views["K562_day6"],"ridge":pred["linear_kernel_ridge"],
               "v2":pred["residual_transfer"],"liu_bilinear":bilinear}
    unique=Counter(g for g,symbol in feature);symbol=dict(feature)
    with np.load(folder/"reused.npz") as obs:
        allowed={g:i for i,g in enumerate(obs["genes"]) if np.isfinite(obs["pilot"][:,i]).all()}
        exclude=set(targets)|set(obs["targets"])
        idx=[i for i,g in enumerate(genes) if g in allowed and unique[g]==1 and symbol[g] not in exclude]
        axis=[genes[i] for i in idx]; fit_axis=[allowed[g] for g in axis]
        known={k:obs[k][:,fit_axis] for k in recipient};q={k:v[:,idx] for k,v in recipient.items()}
        fields={**{"fit_"+k:v for k,v in known.items()},**{"query_"+k:v for k,v in q.items()}}
        np.savez_compressed(folder/"small_inputs.npz", genes=axis,targets=targets,pilot_targets=obs["targets"],
                            observed=obs["pilot"][:,fit_axis],**fields)
    receipt=dict(targets=targets,counts=dict(counts),genes=len(axis),input_sha256=sha(folder/"small_inputs.npz"),
                 plan_sha256=sha(Path(__file__).resolve().parents[1]/"docs/external_rna_v3_small_plan.md"))
    (folder/"small_registration.json").write_text(json.dumps(receipt,indent=2))


def freeze(folder):
    registration=json.loads((folder/"small_registration.json").read_text())
    if registration["input_sha256"]!=sha(folder/"small_inputs.npz"):raise ValueError("Unregistered model inputs")
    with np.load(folder/"small_inputs.npz") as inputs:
        keys=("raw","day6","ridge","v2","liu_bilinear")
        known={k:inputs["fit_"+k] for k in keys};query={k:inputs["query_"+k] for k in keys}
        cfg,forecasts=simple_and_pilot(known,inputs["observed"],query,query)
        np.savez_compressed(folder/"small_forecasts.npz",genes=inputs["genes"],targets=inputs["targets"],**forecasts)
    (folder/"small_seal.json").write_text(json.dumps(dict(forecast_sha256=sha(folder/"small_forecasts.npz"),
        registration_sha256=sha(folder/"small_registration.json"),script_sha256=sha(Path(__file__)),choices=cfg),indent=2))


def observe(folder):
    seal=json.loads((folder/"small_seal.json").read_text())
    if seal["forecast_sha256"]!=sha(folder/"small_forecasts.npz"):raise ValueError("Missing numeric freeze")
    labels,features,cells=metadata(folder)
    with np.load(folder/"small_forecasts.npz") as f:
        symbol_to_row={t:i for i,t in enumerate(["62(mod)",*f["targets"]])};gene_to_row={g:i for i,g in enumerate(f["genes"])}
        n=len(symbol_to_row)
        np.savetxt(folder/"small-genes.map",[gene_to_row.get(g,-1) for g,s in features],fmt="%d")
        np.savetxt(folder/"small-cells.map",[symbol_to_row.get(labels.get(c),-1) for c in cells],fmt="%d")
        subprocess.run([str(folder/"reader"),str(folder/(PREFIX+"matrix.mtx.txt.gz")),str(folder/"small-genes.map"),
                        str(folder/"small-cells.map"),str(n),str(folder/"small-moments.bin")],check=True)
        raw=np.fromfile(folder/"small-moments.bin",dtype=np.float64);counts=raw[:n]
        sums,squares=raw[n:].reshape(2,n,len(gene_to_row))
        center=sums[0]/counts[0];sd=np.sqrt(np.maximum(0,squares[0]/counts[0]-center**2))
        truth=np.divide(sums[1:]/counts[1:,None]-center,sd,where=sd>0,out=np.full_like(sums[1:],np.nan))
        np.savez_compressed(folder/"small_observed.npz",genes=f["genes"],targets=f["targets"],counts=counts,observed=truth)


def metrics(y,bank):
    rows={k:(row_error(y,v),*identity_statistics(y,v)) for k,v in bank.items()};out={}
    for k,(err,margin,loo) in rows.items():
        diff=rows[PRIMARY][2]-loo
        se=np.sqrt((len(diff)-1)/len(diff)*((diff-diff.mean())**2).sum())
        dm=(rows[PRIMARY][1]-margin).mean()
        out[k]=dict(mae=float(err.mean()),identity=float(margin.mean()),error_gain_95=paired_interval(err-rows[PRIMARY][0]),
                    identity_gain_95=[float(dm-1.96*se),float(dm+1.96*se)],target_mae=err.tolist(),target_identity=margin.tolist())
    return out


def score(folder):
    seal=json.loads((folder/"small_seal.json").read_text())
    if seal["forecast_sha256"]!=sha(folder/"small_forecasts.npz") or seal["script_sha256"]!=sha(Path(__file__)):
        raise ValueError("Frozen model or vectors changed")
    with np.load(folder/"small_observed.npz") as o,np.load(folder/"small_forecasts.npz") as f:
        if not all(np.array_equal(f[k],o[k]) for k in ("genes","targets")):raise ValueError("Axes disagree")
        y=o["observed"]
        scored=metrics(y,{k:f[k] for k in f if k not in ("genes","targets")})
        record=dict(targets=f["targets"].tolist(),genes=int(np.isfinite(y).all(0).sum()),counts=o["counts"].tolist(),
                    seal_sha256=sha(folder/"small_seal.json"),metrics=scored)
    (folder/"small_scores.json").write_text(json.dumps(record,indent=2))


def reused(folder):
    with np.load(folder/"reused.npz") as obs:
        targets=obs["targets"].tolist();folds=[]
        for pair in itertools.combinations(range(len(targets)),2):
            test=list(pair);train=[i for i in range(len(targets)) if i not in pair]
            valid=np.isfinite(obs["pilot"][train]).all(0)
            src={k:obs[k][:,valid] for k in SOURCES};y=obs["pilot"][train][:,valid]
            cfg,bank=contrast_forecasts({k:v[train] for k,v in src.items()},y,{k:v[test]-v.mean(0) for k,v in src.items()})
            for k,v in src.items():bank[k+"_sixteenth"]=v[test]/16
            truth=obs["held"][test][:,valid]
            scores={k:dict(mae=row_error(truth,v).tolist(),identity=identity_statistics(truth,v)[0].tolist()) for k,v in bank.items()}
            folds.append(dict(test=[targets[i] for i in pair],scores=scores,primary=cfg[PRIMARY]))
    means={k:{m:float(np.mean([f["scores"][k][m] for f in folds])) for m in ("mae","identity")} for k in folds[0]["scores"]}
    (folder/"small_reused_scores.json").write_text(json.dumps(dict(folds=folds,means=means),indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("prepare","freeze","observe","score","reused"));cli.add_argument("folder",type=Path)
    cli.add_argument("prior",type=Path,nargs="?");a=cli.parse_args()
    if a.mode=="prepare":prepare(a.folder,a.prior)
    else:{"freeze":freeze,"observe":observe,"score":score,"reused":reused}[a.mode](a.folder)
