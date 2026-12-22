"""Estimate shared, reproducible perturbation responses from two pilot profiles."""
import argparse
from hashlib import blake2b
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from neural_transfer_v2 import reliability_weights
from neural_transfer_v2_h9 import pilot_parts,column_index
from ucla_npc_score import digest


def mode_parts(pilots,genes,ranks):
    a,b=np.asarray(pilots,dtype=float)
    if a.shape!=b.shape or a.shape[1]!=len(genes) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Invalid pilot axes or measurements')
    a,b=a-a.mean(0),b-b.mean(0)
    # Gene identity fixes the split under axis reordering and feature subsetting.
    fold=np.array([blake2b(g.encode(),digest_size=1).digest()[0]%2 for g in genes])
    modes={r:np.zeros_like(a) for r in ranks}
    for side in (0,1):
        train,test=fold!=side,fold==side
        if not train.any() or not test.any():continue
        covariance=a[:,train]@b[:,train].T
        eigenvalue,u=np.linalg.eigh((covariance+covariance.T)/2)
        # Positive cross-replicate eigenvalues identify source-supported modes.
        # Each mode's shrinkage is calculated on genes held out of its fitting.
        u=u[:,eigenvalue>0][:,::-1]
        x,y=u.T@a[:,test],u.T@b[:,test]
        mean=(x+y)/2
        weight=reliability_weights((x*y).sum(1),(mean**2).sum(1))
        shrink=weight[:,None]*mean
        for r in ranks:
            modes[r][:,test]=u[:,:r]@shrink[:r]
    return modes


def predict(pilots,genes,variability,parameters):
    common,global_,binned=pilot_parts(pilots,variability)
    k,s,m=parameters['historical_pilot']
    baseline=s*((1-m)*global_+m*binned)
    r,w=parameters['rank'],parameters['mode_weight']
    return k*common+(1-w)*baseline+w*mode_parts(pilots,genes,[r])[r]


def evaluate_source(x,genes,variability,historical,ranks,weights):
    losses=np.zeros((len(ranks),len(weights)));identities=np.zeros_like(losses)
    from neural_transfer_v2_score import metrics
    trials=0
    for i,j in combinations(range(len(x)),2):
        pilot=x[[i,j]];held=x[[k for k in range(len(x)) if k not in (i,j)]]
        c,g,b=pilot_parts(pilot,variability);k,s,m=historical
        old=s*((1-m)*g+m*b)
        modes=mode_parts(pilot,genes,ranks)
        zero=abs(held).mean()
        for ri,r in enumerate(ranks):
            for wi,w in enumerate(weights):
                prediction=k*c+(1-w)*old+w*modes[r]
                errors,margin=metrics(held,prediction)
                losses[ri,wi]+=errors.mean()/zero
                identities[ri,wi]+=margin.mean()
        trials+=1
    return dict(relative_mae=(losses/trials).tolist(),identity=(identities/trials).tolist(),pilot_splits=trials)


def fit(archive,output):
    a=archive/'neural-transfer-v2'
    sources=[archive/'2026-11-30-wtc-recurrence/derived/panel.npz',a/'early.npz',a/'late.npz',a/'h9-forecasts.npz']
    with np.load(sources[0]) as h,np.load(sources[1]) as e,np.load(sources[2]) as l,np.load(sources[3]) as f:
        genes=f['genes'].tolist();variability=f['variability'];historical=f['pilot_parameters']
        hon=h['npc'][:,:,column_index(h['genes'],genes)].astype(float)
        uc=column_index(e['genes'],genes)
        ucla=np.concatenate([e['observed'][:,:,uc],l['observed'][:,:,uc]])
    ranks=[1,2,4,8,64];weights=[0.,.125,.25,.5,.75,1.]
    summaries={lab:evaluate_source(x,genes,variability,historical,ranks,weights)
               for lab,x in [('hon',hon),('ucla',ucla)]}
    scale=np.stack([d['relative_mae'] for d in summaries.values()])
    ri,wi=np.unravel_index(np.argmin(scale.mean(0)),scale.shape[1:])
    output.write_text(json.dumps(dict(rank=ranks[ri],mode_weight=weights[wi],historical_pilot=historical.tolist(),
                                      ranks=ranks,weights=weights,sources=summaries,
                                      inputs={p.name:digest(p) for p in sources}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();fit(a.archive,a.output)
