"""Check whether sealed RNA predictions identify the right organoid within each tissue."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from organoid_recipient_calibration import read_outcome_rows
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def pairing_metrics(outcomes, forecasts, tissue, orders):
    if not np.isfinite(outcomes).all() or not np.isfinite(forecasts).all():
        raise ValueError('Pairing requires exactly the same finite gene panel for every donor')
    donors=np.arange(len(tissue))
    if not (np.sort(orders,axis=1)==donors).all() or not (tissue[orders]==tissue).all():
        raise ValueError('Shuffle complete donor profiles only within their own tissue')
    # Computing each possible donor-pair distance once avoids allocating permuted gene tensors.
    error=cdist(outcomes,forecasts,metric='cityblock')/outcomes.shape[1]
    measured=outcomes.astype(float,copy=True)
    predicted=forecasts.astype(float,copy=True)
    for label in np.unique(tissue):
        rows=tissue==label
        measured[rows]-=measured[rows].mean(0)
        predicted[rows]-=predicted[rows].mean(0)
    products=measured@predicted.T
    scale=np.linalg.norm(measured)*np.linalg.norm(predicted)
    correlations=products[donors,orders].sum(1)/scale if scale>1e-8 else np.zeros(len(orders))
    return error[donors,orders].mean(1),correlations


def score(index,folder,draws=9999):
    training=json.loads((folder/'training.json').read_text())
    matrix=index/'organoid_94_gene_effect.npz'
    if digest(matrix)!=training['release_sha256']:
        raise ValueError('Release differs from the original calibration assay')
    with np.load(folder/'training.npz') as b:
        held=b['held_models'];groups=b['groups'][axis_map(b['ids'],held)]
    if not len(np.unique(groups))==len(groups)==44:
        raise ValueError('Donor pairing requires unique held donors')
    with np.load(matrix) as b:released_genes=b['symbol']
    values=read_outcome_rows(matrix,held)
    report={}
    for panel in ('published','all'):
        base=folder/panel
        seal=json.loads((base/'anchor_seal.json').read_text())
        if digest(base/seal['file'])!=seal['sha256']:
            raise ValueError('Anchor forecast changed after freeze')
        with np.load(base/seal['file']) as b:
            chosen=b['genes'];y=values[np.ix_(axis_map(groups,b['units']),axis_map(released_genes,chosen))]
            p=b['forecasts'][list(b['methods']).index('anchor_433_fitted')]
            tissue=b['tissue'];screen=held[axis_map(groups,b['units'])]
        for label,keep in [('all',np.ones(len(tissue),bool)),('strict_identity',screen!='ACH-003330')]:
            t=tissue[keep];donors=np.arange(len(t));orders=np.tile(donors,(draws+1,1))
            rng=np.random.default_rng(413280)
            for group in np.unique(t):
                rows=donors[t==group]
                # Independent permutations preserve cross-gene covariance within each organoid.
                if len(rows)>1:orders[1:,rows]=rng.permuted(orders[1:,rows],axis=1)
            err,corr=pairing_metrics(y[keep],p[keep],t,orders)
            entry=dict(donors=len(t),exchangeable_donors=int(sum(sum(t==a) for a in set(t) if sum(t==a)>1)),
                       genes=len(chosen),draws=draws,anchor_sha256=seal['sha256'])
            for name,v,lower in [('mae',err,True),('within_tissue',corr,False)]:
                null=v[1:];exceed=(null<=v[0]) if lower else (null>=v[0])
                entry[name]=dict(observed=float(v[0]),shuffle_mean=float(null.mean()),
                                 shuffle_interval=np.quantile(null,[.025,.975]).tolist(),
                                 one_sided_p=float((1+sum(exceed))/(draws+1)))
            report[panel+'_'+label]=entry
    (folder/'within_tissue_pairing.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=Path);parser.add_argument('folder',type=Path)
    args=parser.parse_args();score(args.index,args.folder)
