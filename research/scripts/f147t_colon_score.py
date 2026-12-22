"""Score held F147T guide-depletion rankings against predictions frozen before assay access."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom,rankdata
from sklearn.metrics import average_precision_score

from f147t_colon_forecast import STUDY
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def aggregate_guides(values,symbols,minimum):
    frame=pd.DataFrame(values,index=symbols)
    # Replicates remain distinct through within-gene guide aggregation.
    good=np.isfinite(frame).all(1);grouped=frame[good].groupby(level=0,sort=True)
    rep=grouped.median();counts=grouped.size().loc[rep.index].to_numpy()
    rep=rep.loc[counts>=minimum]
    return rep.index.to_numpy(str),rep.to_numpy().mean(1),rep.to_numpy(),counts[counts>=minimum]


def spearman(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return 0.
    a=rankdata(x);b=rankdata(y)
    return float(np.corrcoef(a,b)[0,1])


def rank_metrics(actual,forecast,genes,conventional):
    finite=np.isfinite(actual)&np.isfinite(forecast)&np.isfinite(conventional)
    y,p,names,ctl=actual[finite],forecast[finite],genes[finite],conventional[finite]
    n=len(y);k=min(100,n);decile=max(1,int(np.ceil(.1*n)))
    rank_y=np.lexsort((names,y));rank_p=np.lexsort((names,p));hit=np.zeros(n,dtype=bool);hit[rank_y[:decile]]=True
    count=len(set(rank_y[:k])&set(rank_p[:k]));no_order=np.ptp(p)==0
    bins=np.minimum(9,((rankdata(ctl,method='average')-1)*10/n).astype(int))
    within=[spearman(y[bins==b],p[bins==b]) for b in np.unique(bins) if sum(bins==b)>1]
    return dict(observed=n,spearman=spearman(y,p),no_ordering=bool(no_order),top100_overlap=None if no_order else count,
                top100_hypergeometric_p=None if no_order else float(hypergeom.sf(count-1,n,k,k)),
                top100_bottom_decile_precision=None if no_order else float(hit[rank_p[:k]].mean()),
                bottom_decile_average_precision=float(average_precision_score(hit,-p)),
                mean_within_conventional_decile_spearman=float(np.mean(within)))


def score(root):
    study=root/'analyses'/STUDY
    hashes=json.loads((study/'global_seal.json').read_text())['files']
    if any(digest(study/n)!=v for n,v in hashes.items()):raise ValueError('Forecast freeze changed')
    source=study/'assay_depletion.npz'
    if digest(source)!=json.loads((study/'assay_depletion.json').read_text())['prepared_sha256']:raise ValueError('Outcome import changed')
    report={}
    with np.load(source) as b:all_genes=b['genes'];observed=b['replicate_scores'];counts=b['guide_counts']
    for panel,filename in [('trplet_shared','shared_forecasts.npz'),('all','all_forecasts.npz')]:
        with np.load(study/filename) as bank:
            target=bank['genes'];ids=list(bank['ids']);methods=list(bank['methods']);forecasts=bank['p']
        matched=np.isin(target,all_genes)
        go=np.flatnonzero(matched);yo=axis_map(all_genes,target[go])
        ix=counts[yo]>=2;out={}
        for minimum,sel in [('two_guides',ix),('one_guide',np.ones(len(ix),bool))]:
            tx=go[sel];oy=yo[sel];names=target[tx]
            baseline=forecasts[methods.index('conventional_mean'),0,tx]
            y=observed[:,:,oy,:];m=y.mean(axis=3)
            for day,di in [('d36',1),('d21',0)]:
                if minimum=='one_guide' and day=='d21':continue
                for state,si in [('WT',0),('KO',1),('difference',None)]:
                    measured=m[si,di] if si is not None else m[1,di]-m[0,di]
                    sub={}
                    for method,p in zip(methods,forecasts):
                        pred=p[si,tx] if si is not None else p[1,tx]-p[0,tx]
                        row=rank_metrics(measured.astype(float),pred.astype(float),names,baseline)
                        if state=='difference' and day=='d36' and minimum=='two_guides':
                            mask=names!='TP53';row['spearman_remove_TP53']=spearman(measured[mask],pred[mask])
                        if si is not None and minimum=='two_guides' and day=='d36':
                            row['screen_replicate_spearman']=[spearman(y[si,di,:,j],pred) for j in range(y.shape[3])]
                            row['rna_replicate_spearman']=[spearman(measured,p[ids.index('F147T_'+state+'_RNA'+str(j)),tx]) for j in [1,2,3]]
                        sub[method]=row
                    out[minimum+'_'+day+'_'+state]=sub
        rep={}
        for si,state in enumerate(['WT','KO']):
            a=observed[si,1,yo[ix]]
            rep[state]={'pairwise':[spearman(a[:,i],a[:,j]) for i in range(a.shape[1]) for j in range(i+1,a.shape[1])],
                        'split_half':spearman(a[:,::2].mean(1),a[:,1::2].mean(1))}
        dy=observed[1,1,yo[ix]]-observed[0,1,yo[ix]]
        rep['difference']={'pairwise':[spearman(dy[:,i],dy[:,j]) for i in range(dy.shape[1]) for j in range(i+1,dy.shape[1])],
                           'split_half':spearman(dy[:,::2].mean(1),dy[:,1::2].mean(1))}
        report[panel]=dict(assay_repeatability=rep,proposed_genes=len(target),at_least_one=int(len(yo)),at_least_two=int(ix.sum()),scores=out)
    (study/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);args=a.parse_args();score(args.root)
