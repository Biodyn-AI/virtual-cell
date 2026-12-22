"""Freeze Sanger local-mixture parameters exclusively from 146 historical cancer-cell screens."""
import argparse
import inspect
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fresh_organoid_sanger_fit import historical_weights, local_components
from organoid_trplet_score import axis_map
from pancrispr_landmark import component_forecasts, group_folds, severity, sparse_ridge, standardize


def build(study, destination):
    destination.mkdir(parents=True,exist_ok=True)
    with np.load(study/'inputs.npz') as inputs,np.load(study/'forest_axis.npz') as axis:
        # Only the historical rows and their tissue labels enter the distributable weights.
        pilot=axis['pilot']; genes=axis['safe_targets']; x=inputs['train_x'][:,axis_map(inputs['pilot'],pilot)]
        y=inputs['train_y'][:,axis_map(inputs['genes'],genes)]; folds=group_folds(inputs['development_tissue'])
    features=np.zeros((len(genes),1),dtype=int)
    oof,_=local_components(x,y,x[:1],features,folds)
    names=[k for k in oof if k!='published_features_ridge']
    _,weights,bins=historical_weights(np.stack([oof[k] for k in names]),y)
    np.savez_compressed(destination/'parameters.npz',genes=genes,pilot=pilot,historical_x=x,historical_y=y,
                        components=names,weights=weights,bins=bins)
    kernels=[sparse_ridge,standardize,severity,component_forecasts]
    (destination/'sanger_kernels.py').write_text('"""Frozen numerical kernels from the Project Score landmark model."""\nimport numpy as np\n\n'+'\n\n'.join(inspect.getsource(f) for f in kernels))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study',type=Path);parser.add_argument('destination',type=Path);args=parser.parse_args()
    with threadpool_limits(limits=1):build(args.study,args.destination)
