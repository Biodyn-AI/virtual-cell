"""Estimate portable human-protein turnover rates from independently observed source cultures."""
import hashlib
import warnings

import numpy as np


def interpolate(early,late,hour):
    if not 0<hour<16:raise ValueError('Historical clock must precede 16 hours')
    early=np.asarray(early,float);late=np.asarray(late,float)
    observed=np.isfinite(early+late)&(early>=0)&(early<=1)&(late>=0)&(late<=1)
    w=(16-hour)/(24-hour)
    geometric=np.full(early.shape,np.nan);linear=geometric.copy()
    geometric[observed]=early[observed]**(1-w)*late[observed]**w
    linear[observed]=early[observed]*(1-w)+late[observed]*w
    return geometric,linear


def primary_order(genes,limit):
    return np.array(sorted(range(len(genes)),key=lambda i:hashlib.sha256(('F115|'+genes[i]).encode()).digest())[:limit],dtype=int)


def estimate_rates(fraction):
    """Estimate additive culture loss from paired genes, then shrink centered gene deviations."""
    rate=-np.log(np.clip(fraction,1e-5,1.))/16
    n,m=rate.shape
    # Pairwise medians use only jointly observed genes. Equal laboratory weighting
    # prevents a high-coverage assay from choosing the reference culture.
    edges=[];differences=[]
    for a in range(m):
        for b in range(a+1,m):
            take=np.isfinite(rate[:,a]+rate[:,b])
            if not take.any():continue
            row=np.zeros(m);row[a]=1.;row[b]=-1.
            edges.append(row);differences.append(np.median(rate[take,a]-rate[take,b]))
    if np.linalg.matrix_rank(np.vstack([*edges,np.ones(m)]))!=m:raise ValueError('Disconnected source laboratories')
    offsets=np.linalg.lstsq(np.vstack([*edges,np.ones(m)]),np.array([*differences,0.]),rcond=None)[0]
    offsets-=np.median(offsets)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        raw=np.nanmedian(rate,axis=1);corrected=np.nanmedian(rate-offsets,axis=1)
    anchor=np.nanmedian(corrected);nobs=np.isfinite(rate).sum(1)
    w=nobs/(nobs+2);baseline=np.nanmedian(raw)
    def survival(k):return np.exp(-16*np.maximum(0,k))
    output={'nominee':survival(anchor+w*(np.where(np.isfinite(corrected),corrected,anchor)-anchor)),
            'unshrunk':survival(np.where(np.isfinite(corrected),corrected,anchor)),
            'no_culture_offsets':survival(baseline+w*(np.where(np.isfinite(raw),raw,baseline)-baseline)),
            'no_gene_term':np.repeat(survival(anchor),n)}
    return output,offsets
