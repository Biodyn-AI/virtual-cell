"""Use the opposite held experimental group as a reference on each neural pilot panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from neural_pilot_retrieval import directions, ranks


def assess(measured, predicted):
    if measured.shape!=predicted.shape or measured.ndim!=3 or len(measured)!=2:
        raise ValueError('Two disjoint held groups with aligned interventions and genes are required')
    correlation=directions(measured) @ directions(predicted).transpose(0,2,1)
    diagonal=np.diagonal(correlation,axis1=1,axis2=2)
    if diagonal.shape[1]<2:raise ValueError('Need two or more interventions')
    rank,hit=ranks(correlation)
    return dict(mae=np.abs(measured-predicted).mean(2),
                identity=diagonal-(correlation.sum(2)-diagonal)/(diagonal.shape[1]-1),
                first_place=hit,mean_rank=rank)


def study(folder):
    with np.load(folder/'late.npz') as held:
        y=held['profiles'].astype(float);genes=held['genes'];targets=held['targets']
    def check(z):
        if not np.array_equal(genes,z['genes']) or not np.array_equal(targets,z['targets']):
            raise ValueError('Axes differ from the original frozen panel')
    with np.load(folder/'pilot-forecasts.npz') as bank:
        check(bank)
        predictions=dict(zip(bank['methods'],bank['predictions']))
    precision=folder/'precision-forecast.npz'
    if precision.exists():
        with np.load(precision) as z:
            check(z)
            predictions['source_calibrated_reliability']=z['prediction']
    repeat=assess(y,y[::-1])
    scores={}
    weights=np.random.default_rng(515).multinomial(len(targets),[1/len(targets)]*len(targets),5000)/len(targets)
    for n,p in [*predictions.items(),('opposite_held_group',None)]:
        v=repeat if p is None else assess(y,np.broadcast_to(p,y.shape))
        entry={k:float(values.mean()) for k,values in v.items()}
        for k,sign in [('mae',-1),('identity',1),('first_place',1)]:
            gains=sign*(v[k]-repeat[k]).mean(0)
            entry[k+'_gain_over_repeat_95']=np.quantile(weights@gains,[.025,.975]).tolist()
        scores[n]=entry
    return dict(genes=len(genes),targets=targets.tolist(),held_sha256=hashlib.sha256((folder/'late.npz').read_bytes()).hexdigest(),
                methods=scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(study(args.folder),indent=2,allow_nan=False)+'\n')
