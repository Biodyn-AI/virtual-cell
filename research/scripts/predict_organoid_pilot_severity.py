"""Estimate a repeat fitness screen from named measurements of the frozen pilot genes."""
import argparse
from pathlib import Path

import numpy as np


def coefficients(x,y):
    centered=x-x.mean()
    slope=centered@(y-y.mean())/max(centered@centered,1e-12)
    return np.array([y.mean()-slope*x.mean(),slope])


def profile(center,panel,pilot):
    reference=center[panel]-center[panel].mean()
    slope=((pilot-pilot.mean(1,keepdims=True))@reference)/(reference@reference+1e-10)
    offset=np.median(pilot-slope[:,None]*center[panel],axis=1)
    return offset[:,None]+slope[:,None]*center


def make_fit(center,genes,panel,first,second):
    # The first conversion aligns pilot units with the training median. The
    # second converts the reconstructed profile onto the repeat assay's scale.
    first_scale=coefficients(first,center)
    pilot=first_scale[0]+first_scale[1]*first[panel][None,:]
    fitted=profile(center,panel,pilot)[0]
    eligible=np.ones(len(genes),bool)
    eligible[panel]=False
    second_scale=coefficients(fitted[eligible],second[eligible])
    return dict(center=center,genes=genes,panel=panel,first_scale=first_scale,second_scale=second_scale)


def predict(fit,query_genes,values):
    names=np.asarray(query_genes)
    values=np.asarray(values,dtype=float)
    if names.ndim!=1 or len(np.unique(names))!=len(names) or values.ndim!=2 or values.shape[1]!=len(names):
        raise ValueError('Provide a samples-by-genes matrix with a unique gene symbol per column')
    columns={name:i for i,name in enumerate(names)}
    required=fit['genes'][fit['panel']]
    if any(n not in columns for n in required):
        raise ValueError('Missing required pilot gene')
    pilot=values[:,[columns[n] for n in required]]
    if not np.isfinite(pilot).all():
        raise ValueError('Pilot contains an unmeasured value')
    offset,slope=fit['first_scale']
    estimate=profile(fit['center'],fit['panel'],offset+slope*pilot)
    offset,slope=fit['second_scale']
    return offset+slope*estimate


def remove_global_shift_and_scale(profiles,center):
    """Residualize assay-wide effects as a scoring diagnostic, independently per sample."""
    centered=center-center.mean()
    values=profiles-profiles.mean(1,keepdims=True)
    return values-(values@centered)[:,None]*centered/max(centered@centered,1e-12)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','query','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    with np.load(args.fit) as fit,np.load(args.query) as query:
        forecast=predict(fit,query['genes'],query['fitness'])
        np.savez_compressed(args.output,genes=fit['genes'],fitness=forecast)
