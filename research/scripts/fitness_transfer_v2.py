"""Forecast Broad knockout fitness from basal expression, with an optional independent screen."""
import argparse
import json
from pathlib import Path

import numpy as np


def centered_corr(y, p):
    observed = y - y.mean(0)
    predicted = p - p.mean(0)
    denom = np.linalg.norm(observed) * np.linalg.norm(predicted)
    return float(np.sum(observed * predicted) / denom) if denom else 0.


def local_model(x, y, query):
    """One within-gene response slope, damped for nearly constant source measurements."""
    dx = x - x.mean(0)
    dy = y - y.mean(0)
    variance = np.sum(dx * dx, axis=0)
    slopes = np.sum(dx * dy, axis=0) / (1.10 * variance + 0.005)
    intercept = np.median(y - slopes * x, axis=0)
    return intercept + query * slopes


def sparse_regression(x,y,query):
    """Elastic net on the ten best correlated of up to 512 high-variance source features."""
    n=len(x)
    idx=np.argsort(-x.std(0),kind='stable')[:512]
    center=x[:,idx].mean(0)
    scale=np.maximum(x[:,idx].std(0),1e-5)
    a=(x[:,idx]-center)/scale
    q=(query[:,idx]-center)/scale
    mean=y.mean(0)
    cov=(a.T@(y-mean))/n
    gram=(a.T@a)/n
    top=np.argsort(-np.abs(cov),axis=0,kind='stable')[:10].T
    out=np.empty((len(query),y.shape[1]),dtype='f4')
    for begin in range(0,y.shape[1],512):
        cols=np.arange(begin,min(begin+512,y.shape[1]))
        ix=top[cols]
        b=cov[ix,cols[:,None]]
        local=gram[ix[:,:,None],ix[:,None,:]]
        beta=np.zeros_like(b)
        penalty=.18*np.max(np.abs(b),axis=1)
        for _ in range(18):
            for j in range(ix.shape[1]):
                partial=b[:,j]-np.sum(local[:,j,:]*beta,axis=1)+local[:,j,j]*beta[:,j]
                beta[:,j]=np.sign(partial)*np.maximum(np.abs(partial)-penalty,0)/(local[:,j,j]+.25)
        out[:,cols]=mean[cols]+np.einsum("ngk,gk->ng",q[:,ix],beta)
    return out


def make_features(x, y, query, supply, new_supply):
    ref = np.median(y, axis=0)
    avg = y.mean(0)
    scale = np.maximum(x.std(0), .1)
    features, incoming = (x-x.mean(0))/scale, (query-x.mean(0))/scale
    gram = (features @ features.T) / x.shape[1]
    cross = (incoming @ features.T) / x.shape[1]
    eigen, vectors = np.linalg.eigh(gram.astype(float))
    projection = cross @ vectors
    y_projection = vectors.T @ (y-avg)
    sims = cross / np.maximum(np.sqrt(np.maximum(np.diag(gram),0)),1e-6)
    neighbors = np.argsort(-sims, axis=1, kind="stable")
    shape = (len(query), y.shape[1])
    forecasts = dict(median=np.broadcast_to(ref, shape), mean=np.broadcast_to(avg, shape),
                     calibrated_local=local_model(x,y,query), enzyme_local=local_model(supply,y,new_supply))
    for k in (5,15):
        forecasts["neighbors_"+str(k)] = y[neighbors[:,:min(k,len(y))]].mean(1)
    for penalty, name in ((.1,"ridge_lo"),(1.,"latent_ridge"),(4.,"ridge_hi")):
        forecasts[name] = (avg + (projection / (np.maximum(eigen,0)+penalty)) @ y_projection).astype('f4')
    for components in (8,24):
        ii=np.flatnonzero(eigen>1e-6)[-components:]
        forecasts["pcr_"+str(components)]=(avg+(projection[:,ii]/(eigen[ii]+.1))@y_projection[ii]).astype('f4')
    return forecasts


def fit_calibration(v,y,strength):
    """Shrink each gene's slopes toward a shared fit, using only out-of-fold source predictions."""
    n,g,k = v.shape
    flat=v.reshape(-1,k)
    eye=np.eye(k)
    common=np.linalg.solve(flat.T@flat+0.0001*len(flat)*eye,flat.T@y.ravel())
    fitted=np.empty((g,k))
    for start in range(0,g,256):
        sl=slice(start,start+256)
        z=v[:,sl].transpose(1,0,2).astype(float)
        expected=y[:,sl].T
        residual=np.abs(expected - z@common)
        cutoff=np.maximum(1.5*np.median(residual,axis=1,keepdims=True),.03)
        weights=np.minimum(1.,cutoff/np.maximum(residual,1e-10))
        zt=(z*weights[:,:,None]).transpose(0,2,1)
        gram=zt@z
        # Local feature variances give the penalty the units of an equivalent number of cells.
        penalty=strength*(np.diagonal(gram,axis1=1,axis2=2)/n+.0003)
        rhs=(zt@expected[:,:,None])[:,:,0]+penalty*common
        fitted[sl]=np.linalg.solve(gram+penalty[:,None,:]*eye,rhs[:,:,None])[:,:,0]
    return common, fitted


def apply_calibration(v,fit):
    return np.einsum("ngk,gk->ng",v,fit[1],optimize=True)


def tissue_folds(tissues):
    # Balance fold sizes using tissue counts alone. No held labels or numerical responses enter.
    folds=[[] for _ in range(min(4,len(set(tissues))))]
    sizes=[0]*len(folds)
    for t in sorted(set(tissues),key=lambda z:(-sum(tissues==z),z)):
        j=int(np.argmin(sizes)); folds[j].append(t); sizes[j]+=sum(tissues==t)
    return [np.isin(tissues,fs) for fs in folds]


def base(x,y,q,supply,new_supply,expr,query_expr,paired,processed,new_processed):
    pred=make_features(x,y,q,supply,new_supply)
    pred["elastic_net"]=sparse_regression(x,y,q)
    if paired:
        pred["published_processed"]=new_processed
        pred["processed_local"]=local_model(processed,y,new_processed)
        pred["processed_corrected"]=new_processed+np.median(y-processed,axis=0)
        pred["same_cell"]=q
        pred["bias_corrected"]=q+np.median(y-x,axis=0)
        r=make_features(expr,y,query_expr,supply,new_supply)
        pred["expression_local"]=r["calibrated_local"]
        pred["expression_ridge"]=r["latent_ridge"]
    return pred


def calibration_features(pred,paired,include_enzyme):
    names=["mean","calibrated_local","neighbors_5","latent_ridge","ridge_lo","ridge_hi","elastic_net","pcr_8"]
    if paired:names+=["bias_corrected","expression_local","expression_ridge","processed_local","processed_corrected"]
    if include_enzyme:names.append("enzyme_local")
    return np.stack([pred[n]-pred["median"] for n in names],axis=-1).astype("f4")


def predict(x,y,query,supply,new_supply,expr,query_expr,tissues,paired,processed=None,new_processed=None):
    """Fit on labeled calibration cells. A new cell contributes only its declared covariates."""
    folds=tissue_folds(tissues)
    if len(folds)<3:raise ValueError("At least three development tissues required")
    oof={}
    for v in folds:
        a=~v
        values=base(x[a],y[a],x[v],supply[a],supply[v],expr[a],expr[v],paired, processed[a] if paired else None,processed[v] if paired else None)
        for name,arr in values.items():
            if name not in oof:oof[name]=np.zeros_like(y)
            oof[name][v]=arr
    pred=base(x,y,query,supply,new_supply,expr,query_expr,paired,processed,new_processed)
    score=lambda p:float(np.abs(y-p).mean(dtype=float))
    ordered=sorted(oof,key=lambda n:score(oof[n]))
    best=None
    for i,first in enumerate(ordered):
        for second in ordered[i:]:
            for frac in (.25,.5,.75,1.):
                loss=score(frac*oof[first]+(1-frac)*oof[second])
                if best is None or loss<best[0]:best=(loss,first,second,frac)
    _,one,two,f=best
    pred["validation_blend"]=f*pred[one]+(1-f)*pred[two]
    recipe={'blend':[one,two,f],'base_cv_mae':{m:score(oof[m]) for m in ordered}}
    dy=y-oof["median"]
    for full, label in ((False,'empirical_stack'),(True,'structured_stack')):
        z=calibration_features(oof,paired,full)
        zq=calibration_features(pred,paired,full)
        losses={}
        for strength in (8.,32.,128.):
            estimate=np.empty_like(y)
            for v in folds:
                fit=fit_calibration(z[~v],dy[~v],strength)
                estimate[v]=apply_calibration(z[v],fit)
            losses[strength]=score(oof["median"]+estimate)
        strength=min(losses,key=losses.get)
        fit=fit_calibration(z,dy,strength)
        pred[label]=pred["median"]+apply_calibration(zq,fit)
        if not full:
            pred["pooled_stack"]=pred["median"]+zq@fit[0]
        recipe[label]=dict(strength=strength,development_losses=losses,pooled_slopes=fit[0].tolist())
    return pred,recipe


def freeze(folder):
    with np.load(folder/"inputs.npz") as d:
        t=d["development"]; expr=d["expr"]; supply=d["enzyme"]
        for paired,regime in ((False,"rna"),(True,"paired")):
            x=d["paired"] if paired else expr
            p,settings=predict(x[t],d["dev"],x[~t],supply[t],supply[~t],
                               expr[t],expr[~t],d["tissues"][t],paired,
                               d["processed"][t] if paired else None,d["processed"][~t] if paired else None)
            np.savez_compressed(folder/(regime+".npz"),methods=np.array(list(p)),cells=d["cells"][~t],
                                genes=d["genes"],predictions=np.stack(list(p.values())).astype('f4'))
            (folder/(regime+"_fit.json")).write_text(json.dumps(settings,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    freeze(parser.parse_args().folder)
