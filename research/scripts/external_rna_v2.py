"""Calibrate portable donor signatures, freeze their predictions, and score held interventions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg

SCREENS=("K562_day6","RPE1_day7","ENCODE_K562","ENCODE_HepG2")
PRIMARY="residual_transfer"


def sha(p):
    with p.open("rb") as stream:
        h=hashlib.sha256()
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def row_error(y,p):
    return np.nanmean(abs(y-p),axis=1)


def fitted_grams(x,q):
    """Linear and degree-two cosine kernels distinguish relative source response patterns."""
    a,b=normalized(x),normalized(q)
    gram,cross=a@a.T,b@a.T
    output={}
    for power,train_kernel,query_kernel in ((1,gram,cross),(2,(gram+gram**2)/2,(cross+cross**2)/2)):
        eigen,vectors=linalg.eigh(train_kernel,check_finite=False)
        output[power]=(np.maximum(eigen,0),vectors,query_kernel@vectors)
    return output, cross


def model_predictions(x,y,q,val,only_primary=None):
    """Validation rows are the first rows of q. Its remaining rows have no outcome input.

    In inference mode pass the saved primary setting and q containing only new source rows.
    """
    x,y,q=np.asarray(x,float),np.asarray(y,float),np.asarray(q,float)
    if not all(np.isfinite(v).all() for v in (x,y,q)):
        raise ValueError("Expected finite modeling panels")
    if x.shape!=y.shape or x.shape[1]!=q.shape[1]:
        raise ValueError("Donor and receiver axes disagree")
    v=0 if only_primary else len(val)
    center_x=x.mean(axis=0);center=np.median(y,axis=0)
    xc,qc=x-center_x,q-center_x
    yc=y-center
    # Estimate a shared donor conversion before shrinking each gene toward it.
    ss=(xc*xc).sum(axis=0); xy=(xc*yc).sum(axis=0)
    shared=np.sum(xy)/max(np.sum(ss),1e-10)
    slopes=(xy+np.median(ss)*shared)/(ss+np.median(ss)+1e-12)
    donor=qc*slopes
    train_donor=xc*slopes
    best, bank={}, {}
    def offer(name, settings, pred):
        if only_primary:
            if name==PRIMARY and settings==only_primary:
                bank[name]=pred
            return
        error=float(row_error(val,pred[:v]).mean())
        if name not in best or error < best[name]["mae"]:
            best[name]={"mae":error,"settings":settings}
            bank[name]=np.asarray(pred[v:],dtype=np.float32)

    grams,cross=fitted_grams(xc,qc)
    if not only_primary:
        offer("unchanged",{},np.zeros_like(q));offer("recipient_median",{},np.broadcast_to(center,q.shape))
        offer("raw_donor_liu_single_source",{},q)
        for g in (0,.125,.25,.5,.75,1,1.25,1.5):
            offer("scaled_donor",{"gain":g},center+g*shared*qc)
            offer("gene_slope",{"gain":g},center+g*donor)
        for k in (1,5,15,50):
            k=min(k,len(x))
            neighbors=np.argpartition(-cross,k-1,axis=1)[:,:k]
            w=np.maximum(np.take_along_axis(cross,neighbors,axis=1),0)
            w/=np.maximum(w.sum(axis=1,keepdims=True),1e-12)
            # Sum one neighbor at a time to avoid expanding the gene axis fiftyfold.
            predicted=np.zeros_like(q)
            for j in range(k): predicted+=w[:,j,None]*yc[neighbors[:,j]]
            for gain in (.25,.5,1):
                offer("nearest",{"neighbors":k,"gain":gain},center+gain*predicted)
        # Source PCA projected back onto the same RNA axes has a calibrated direct-transfer scale.
        _,_,vectors=linalg.svd(xc,full_matrices=False,check_finite=False,lapack_driver='gesdd')
        for k in (5,10,25,50):
            pc=vectors[:k]
            projected=qc @ pc.T @ pc
            for g in (.25,.5,1,1.25):
                offer("lowrank_scaled_donor",{"dimension":k,"gain":g},center+g*shared*projected)
        # Bilinear ridge with source perturbation PCs and recipient gene PCs.
        # This variant learns the two embeddings on training interventions only.
        _,_,gene_pc=linalg.svd(yc-yc.mean(axis=0),full_matrices=False,check_finite=False)
        for k in (5,10,25):
            pc=vectors[:k];gy=gene_pc[:k]
            z=xc @ pc.T;zq=qc @ pc.T
            for ridge in (.1,1,10):
                beta=linalg.solve(z.T@z+ridge*np.eye(len(pc)),z.T@(yc@gy.T),assume_a="pos")
                offer("bilinear",{"dimension":k,"ridge":ridge},center+zq@beta@gy)
    for power,(eigen,u,qu) in grams.items():
        if only_primary and power!=only_primary["power"]:
            continue
        # Kernel ridge on the residual preserves the transferable diagonal RNA response
        # even when no closely related perturbation occurs in the calibration panel.
        direct_grid=(only_primary["direct"],) if only_primary else (0.,.5,1.)
        for alpha in direct_grid:
            residual=u.T @ (yc-alpha*train_donor)
            penalties=(only_primary["penalty"],) if only_primary else (.1,1.,10.)
            for penalty in penalties:
                mapped=(qu/(eigen+penalty)) @ residual
                if not only_primary and power==1 and alpha==0:
                    for g in (.25,.5,1.):
                        offer("linear_kernel_ridge",{"penalty":penalty,"gain":g},center+g*mapped)
                gains=(only_primary["local_gain"],) if only_primary else (.25,.5,1.)
                for local_gain in gains:
                    settings=dict(power=power,direct=alpha,penalty=penalty,local_gain=local_gain)
                    offer(PRIMARY,settings,center+alpha*donor+local_gain*mapped)
    if only_primary and PRIMARY not in bank:raise ValueError("Unknown primary model setting")
    return best,bank


def fit_one(folder,reg,name,out):
    with np.load(folder/"source.npz") as donor,np.load(folder/(name+".npz")) as received:
        source={t:i for i,t in enumerate(donor["targets"].tolist())}
        rows=received["targets"].tolist()
        if not np.array_equal(donor["genes"],received["genes"]) or any(reg["splits"][t]=="test" for t in rows):
            raise ValueError("Matching genes and development recipients required")
        train=[t for t in rows if reg["splits"][t]=="train"]
        valid=[t for t in rows if reg["splits"][t]=="validation"]
        test=[t for t in reg["targets"][name] if reg["splits"][t]=="test"]
        lookup={t:i for i,t in enumerate(rows)}
        raw=received["effect"][[lookup[t] for t in train]]
        keep=(np.isfinite(raw).mean(axis=0)>.90) & np.isfinite(donor["effect"]).all(axis=0)
        y=raw[:,keep].astype(float)
        y=np.where(np.isfinite(y),y,np.nanmedian(y,axis=0))
        val=received["effect"][[lookup[t] for t in valid]][:,keep]
        x=donor["effect"][[source[t] for t in train]][:,keep].astype(float)
        q=donor["effect"][[source[t] for t in valid+test]][:,keep].astype(float)
        axis=donor["genes"][keep]
    settings,predictions=model_predictions(x,y,q,val)
    np.savez_compressed(out/(name+"_fit.npz"),genes=axis,x=x.astype("f4"),y=y.astype("f4"),
                        train_targets=train,settings=json.dumps(settings[PRIMARY]["settings"]))
    path=out/(name+"_forecasts.npz")
    np.savez_compressed(path,genes=axis,targets=test,**predictions)
    return dict(forecast_sha256=sha(path),fit_sha256=sha(out/(name+"_fit.npz")),settings=settings,
                train=len(train),validation=len(valid),test=len(test),genes=len(axis))


def identity_statistics(y,p):
    """Leave out the same target from both observations and candidate labels."""
    masks=np.isfinite(y)
    if np.all(masks==masks[0]):
        obs=y[:,masks[0]]
        x=p[:,masks[0]]
        corr=normalized(obs-obs.mean(1,keepdims=True)) @ normalized(x-x.mean(1,keepdims=True)).T
    else:
        corr=np.empty((len(y),len(p)))
        for i,mask in enumerate(masks):
            obs=y[i,mask]
            x=p[:,mask]
            corr[i]=normalized(x-x.mean(1,keepdims=True)) @ normalized((obs-obs.mean())[None,:])[0]
    n=len(corr)
    diag=corr.diagonal().copy()
    row, col = corr.sum(axis=1)-diag, corr.sum(axis=0)-diag
    margin=diag-row/(n-1)
    if n>2:
        leave=(diag.sum()-diag)/(n-1) - (row.sum()-row-col)/((n-1)*(n-2))
    else:
        leave=np.full(n,np.nan)
    return margin, leave


def matched_margin(y,p):
    return identity_statistics(y,p)[0]


def paired_interval(values):
    """Bootstrap whole interventions; gene-level observations of one intervention stay together."""
    rng=np.random.default_rng(8173)
    values=np.asarray(values)
    draws=rng.integers(0,len(values),size=(4000,len(values)))
    return np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist()


def score_one(folder,truth,name,receipt):
    path=folder/(name+"_forecasts.npz")
    if sha(path)!=receipt["forecast_sha256"]:
        raise ValueError("Forecast differs from seal")
    with np.load(path) as f,np.load(truth/(name+".npz")) as o:
        targets=f["targets"].tolist(); genes=f["genes"].tolist()
        if targets!=o["targets"].tolist():raise ValueError("Held target axes differ")
        index={g:i for i,g in enumerate(o["genes"])}
        y=o["effect"][:,[index[g] for g in genes]].astype(float)
        if np.min(np.isfinite(y).sum(1))<100:raise ValueError("Insufficient target-specific observed genes")
        rows={m:(row_error(y,f[m]),*identity_statistics(y,f[m])) for m in f.files if m not in ("genes","targets")}
    summary={}
    for method,(err,identity,leave) in rows.items():
        error_gain=err-rows[PRIMARY][0]
        id_gain=rows[PRIMARY][1]-identity
        leave_gain=rows[PRIMARY][2]-leave
        se=np.sqrt((len(leave)-1)/len(leave)*np.sum((leave_gain-leave_gain.mean())**2))
        summary[method]=dict(mae=float(err.mean()),identity=float(identity.mean()),
            mae_gain_primary_95=paired_interval(error_gain),identity_gain_primary_95=[float(id_gain.mean()-1.96*se),float(id_gain.mean()+1.96*se)],
            target_mae=err.tolist(),target_margin=identity.tolist())
    return dict(targets=targets,genes=len(genes),minimum_observed_genes=int(np.isfinite(y).sum(1).min()),
                units="DESeq2 log2 fold change" if name.startswith("ENCODE") else "source batch-normalized z",
                metrics=summary)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for key,args in (("freeze",("development","registration","output")),("score",("forecast_folder","observations","seal","output")),("predict",("fit","source","output"))):
        part=sub.add_parser(key)
        for arg in args:part.add_argument(arg,type=Path)
    a=cli.parse_args()
    if a.mode=="freeze":
        reg=json.loads(a.registration.read_text());a.output.mkdir(exist_ok=True,parents=True)
        forecasts={name:fit_one(a.development,reg,name,a.output) for name in SCREENS}
        seal=dict(forecasts=forecasts,registration_sha256=sha(a.registration),solver_sha256=sha(Path(__file__)),
                  development_sha256={p.name:sha(p) for p in a.development.glob('*.npz')})
        (a.output/"seal.json").write_text(json.dumps(seal,indent=2))
    elif a.mode=="score":
        seal=json.loads(a.seal.read_text())
        if sha(Path(__file__))!=seal["solver_sha256"]: raise ValueError("Scorer changed after freeze")
        scores={name:score_one(a.forecast_folder,a.observations,name,seal["forecasts"][name]) for name in SCREENS}
        a.output.write_text(json.dumps(dict(seal_sha256=sha(a.seal),scores=scores)))
    else:
        with np.load(a.fit) as f,np.load(a.source) as source:
            if not np.array_equal(f["genes"],source["genes"]):raise ValueError("Source genes differ from model axis")
            _,bank=model_predictions(f["x"],f["y"],source["effect"],None,json.loads(str(f["settings"])))
            np.savez_compressed(a.output,targets=source["targets"],genes=source["genes"],effect=bank[PRIMARY])


if __name__=="__main__":main()
