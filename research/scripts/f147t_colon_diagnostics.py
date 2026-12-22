"""Describe the held F147T assay sampling variability and the genes outside the original comparison panel."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from f147t_colon_forecast import STUDY
from f147t_colon_score import spearman
from organoid_trplet_score import axis_map


def diagnostic(root):
    folder=root/'analyses'/STUDY
    with np.load(folder/'assay_depletion.npz') as b:
        eligible=b['guide_counts']>=2;measured=b['genes'][eligible];rep=b['replicate_scores'][:,:,eligible,:]
    with np.load(folder/'shared_forecasts.npz') as b:shared=b['genes']
    report={}
    for cohort,file in [('registered','shared_forecasts.npz'),('outside_registered','all_forecasts.npz'),('full','all_forecasts.npz')]:
        with np.load(folder/file) as b:
            genes=np.intersect1d(b['genes'],measured)
            if cohort=='outside_registered':genes=np.setdiff1d(genes,shared)
            yi=axis_map(measured,genes);pi=axis_map(b['genes'],genes)
            metrics={};baseline='static_dome_conventional'
            method_names=['anchored_433',baseline,'raw_broad_ridge_4.0','donor_trained_gene_shrinkage']
            if cohort=='registered':method_names.append('canonical_trplet')
            ix=axis_map(b['methods'],method_names)
            # Fixed 100-target selection and model-level ranks use the same gene universe per column.
            p=b['p'][ix,0][:,pi];yr=rep[0,1,yi,:]
        for name,est in zip(method_names,p):metrics[name]=spearman(est,yr.mean(1))
        r=rankdata(p,axis=1);r-=r.mean(axis=1,keepdims=True);r/=np.linalg.norm(r,axis=1,keepdims=True)
        rs=[]
        # Enumerate four independent draws of assay replicate with replacement, conditional on one organoid.
        for draw in product(range(4),repeat=4):
            observed=rankdata(yr[:,draw].mean(1));observed-=observed.mean();observed/=np.linalg.norm(observed)
            rs.append(r@observed)
        rs=np.asarray(rs);delta=rs[:,0]-rs[:,1]
        sd=yr.mean(1).std()
        report[cohort]=dict(genes=len(genes),measured_wt_between_gene_sd=float(sd),
            split_half_wt=spearman(yr[:,::2].mean(1),yr[:,1::2].mean(1)),spearman=metrics,
            matched_replicates_anchor_minus_static=[spearman(p[0],yr[:,j])-spearman(p[1],yr[:,j]) for j in range(4)],
            in_donor_resampled_anchor_minus_static_q025_q50_q975=np.quantile(delta,[.025,.5,.975]).tolist(),
            resamples_improved=int((delta>0).sum()),ordered_replicate_resamples=len(delta))
    (folder/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);diagnostic(p.parse_args().root)
