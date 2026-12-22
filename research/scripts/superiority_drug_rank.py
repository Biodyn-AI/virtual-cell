"""Patient-deletion influences for cell-specific ranking of receiving drug responses."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from superiority_drug_review import read_bank,compare


def jackknife_ranks(prediction,truth):
    rows=len(truth)
    full_total=0.;full_count=0;removed_total=np.zeros(rows);removed_count=np.zeros(rows)
    offdiag=(~np.eye(rows,dtype=bool))[:,:,None]
    for start in range(0,truth.shape[1],16):
        y=truth[:,start:start+16];x=prediction[:,start:start+16];good=np.isfinite(y)&np.isfinite(x)
        x=np.where(good,x,np.nan);y=np.where(good,y,np.nan)
        n=good.sum(axis=0)
        ranksx=rankdata(x,axis=0,nan_policy='omit');ranksy=rankdata(y,axis=0,nan_policy='omit')
        ax=np.nan_to_num(ranksx-(n+1)*.5);ay=np.nan_to_num(ranksy-(n+1)*.5)
        nx=(ax**2).sum(axis=0);ny=(ay**2).sum(axis=0)
        denominator=np.sqrt(nx*ny); valid=(n>=8)&(ny>1e-10)
        values=np.divide((ax*ay).sum(axis=0),denominator,out=np.zeros_like(nx),where=denominator>0)
        full_total+=values[valid].sum();full_count+=valid.sum()
        # Axis zero is the removed donor; axis one is the remaining observation.
        remains=offdiag & good[None,:,:];nnew=n[None,:]-good.astype(int)
        def after(v,ranks):
            above=(v[None,:,:]>v[:,None,:]);tie=(v[None,:,:]==v[:,None,:])
            return np.where(remains,ranks[None,:,:]-above-.5*tie-(nnew[:,None,:]+1)/2,0.)
        xx,yy=after(x,ranksx),after(y,ranksy)
        vx=np.square(xx).sum(axis=1);vy=np.square(yy).sum(axis=1)
        norm=np.sqrt(vx*vy);usable=(nnew>=8)&(vy>1e-10)
        rho=np.divide((xx*yy).sum(axis=1),norm,out=np.zeros_like(vx),where=norm>0)
        removed_count+=usable.sum(axis=1);removed_total+=np.where(usable,rho,0).sum(axis=1)
    return float(full_total/full_count),removed_total/removed_count


def rankings(bank,y,who):
    valid=np.isfinite(y).any(axis=1);y=y[valid];n=len(y)
    names=list(bank);summary=[jackknife_ranks(bank[k][valid],y) for k in names]
    center=np.array([v[0] for v in summary]);deletes=np.stack([v[1] for v in summary])
    influence=(n-1)*(deletes.mean(axis=1,keepdims=True)-deletes)
    rng=np.random.default_rng(625);weights=rng.standard_normal(size=(n,5000))
    replicates=center[:,None]+influence@weights/np.sqrt(n*(n-1))
    idx=names.index(who);comp=np.arange(len(names))!=idx
    best_idx=np.argmax(np.where(comp,center,-np.inf))
    diff=replicates[idx]-replicates[comp].max(axis=0)
    return dict(donors=n,candidate=who,rank=float(center[idx]),best=names[best_idx],best_rank=float(center[best_idx]),
                gain=float(center[idx]-center[best_idx]),ci95=np.quantile(diff,[.025,.975]).tolist(),all_ranks=dict(zip(names,center)))


def run(root,assay):
    path=root/assay
    if assay=='prism':
        with np.load(path/'combined.npz') as q:
            patients=q['patients'];targets=q['targets'];tissues=q['tissues']
        y=np.concatenate([np.load(path/(s+'_truth.npz'))['Y'] for s in ('test','reserve')])
        bank=read_bank(path/'combined_frozen.npz',patients,targets)
        bank.update(read_bank(path/'combined_positive.npz',patients,targets))
        pooled=compare(bank,y,tissues,'robust_stack')
        (path/'pooled_mae.json').write_text(json.dumps(pooled,indent=2)+'\n')
    else:
        with np.load(path/'test.npz') as q:
            patients=q['patients'];targets=q['targets']
        y=np.load(path/'test_truth.npz')['Y'];bank=read_bank(path/'test_frozen.npz',patients,targets)
    report=rankings(bank,y,'robust_stack')
    (path/'rank_uncertainty.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(assay,{k:v for k,v in report.items() if k!='all_ranks'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('assay');a=p.parse_args();run(a.root,a.assay)
