"""Describe the RNA forecast's ability to retrieve intervention identities."""
import argparse
import json
from pathlib import Path
import numpy as np


def ranks(scores):
    """Expected rank and chance of first place when tied forecasts are randomly ordered."""
    correct=np.diagonal(scores,axis1=-2,axis2=-1)[:,:,None]
    tied=np.isclose(scores,correct,rtol=0,atol=1e-12)
    greater=((scores>correct)&~tied).sum(-1)
    count=tied.sum(-1)
    return 1+greater+(count-1)/2,(greater==0)/count


def directions(matrix):
    centered=matrix-matrix.mean(axis=-1,keepdims=True)
    norm=np.linalg.norm(centered,axis=-1,keepdims=True)
    return np.divide(centered,norm,out=np.zeros_like(centered),where=norm>0)


def inspect(directory,output):
    with np.load(directory/'pilot-forecasts.npz') as bank,np.load(directory/'late.npz') as held:
        if not all(np.array_equal(bank[k],held[k]) for k in ('targets','genes')):
            raise ValueError('Pilot and held axes differ')
        truth=directions(held['profiles'])
        methods=dict(zip(bank['methods'].tolist(),bank['predictions']))
        if (directory/'precision-forecast.npz').exists():
            with np.load(directory/'precision-forecast.npz') as variant:
                if not all(np.array_equal(bank[k],variant[k]) for k in ('targets','genes')):
                    raise ValueError('Precision forecast axis mismatch')
                methods['source_calibrated_reliability']=variant['prediction']
        report=dict(targets=bank['targets'].tolist(),groups=len(truth),methods={})
        for name,forecast in methods.items():
            correlations=truth@directions(forecast).T
            rank,hit=ranks(correlations)
            report['methods'][name]=dict(first_place=float(hit.mean()),mean_rank=float(rank.mean()),
                first_place_by_held_group=hit.mean(1).tolist(),rank_by_target=rank.mean(0).tolist())
    output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('output',type=Path)
    inspect(**vars(parser.parse_args()))
