"""Score the two-modality forecasts and candidate ablations on the same Shanghai donors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from organoid_pharmacotyping import ranks
from organoid_pharmacotyping_score import evaluate,truth


def score_joint(source,folder):
    seal=json.loads((folder/'shanghai_joint_seal.json').read_text())
    path=folder/'shanghai_joint.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=seal['joint_sha256']:raise ValueError('Joint seal changed')
    with np.load(path) as bank:
        ids,targets,methods,p=(bank[n] for n in ('ids','targets','methods','forecasts'))
    if ids.tolist()!=seal['recipients'] or targets.tolist()!=seal['targets']:
        raise ValueError('Incompatible joint forecast axes')
    y=ranks(truth(source,folder,'shanghai').loc[ids,targets])
    if not np.isfinite(y).all():raise ValueError('The preregistered joint panel requires both measurements for every donor')
    out={n:evaluate(y,v) for n,v in zip(methods,p)}
    w=np.random.default_rng(864).multinomial(len(ids),np.full(len(ids),1/len(ids)),4000)/len(ids)
    errors=np.abs(p-y).mean(2)@w.T
    i=methods.tolist().index('shared_weight')
    ablations={}
    for n in ('pilot_pooled_drug_ridge','rna','rna_registered_blend','pilot_separate_linear','pilot_neighbors_10'):
        j=methods.tolist().index(n)
        d=errors[j]-errors[i]
        ablations[n]=dict(gain=float(np.abs(p[j]-y).mean()-np.abs(p[i]-y).mean()),donor_95=np.quantile(d,[.025,.975]).tolist())
    gap=np.delete(errors,i,axis=0).min(0)-errors[i]
    return dict(donors=len(ids),targets=targets.tolist(),methods=out,source_rna_weight=seal['shared_weight'],
                candidate_gain_over_ablations=ablations,gain_vs_strongest_95=np.quantile(gap,[.025,.975]).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','folder'):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    (args.folder/'joint_scores.json').write_text(json.dumps(score_joint(args.source,args.folder),indent=2,allow_nan=False)+'\n')
