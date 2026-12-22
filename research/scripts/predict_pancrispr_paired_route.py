"""Predict a library-specific gene effect with the 27-patient-excluded project calibration."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from pancrispr_paired_model import adapted_forecasts
from pancrispr_independent_refit import hash_file
from predict_pancrispr_landmark import align_query


def predict(model,query):
    frozen=json.loads((model/'paired_parameters.json').read_text())
    for fname,sha in frozen['sources'].items():
        if hash_file(model/fname)!=sha:raise ValueError('Changed model file '+fname)
    with np.load(model/'admitted_train.npz') as z,np.load(model/'query_mix.npz') as mix,np.load(model/'route_parameters.npz') as rule:
        u={k:z[k] for k in z.files};np.testing.assert_array_equal(rule['genes'],u['genes'])
        ids,values,known=align_query(query,u['pilot'],np.zeros(len(u['pilot']),dtype='f4'));labels=query['library']
        if labels.shape!=ids.shape or not set(labels)<=set(['Avana','Humagne-CD']):raise ValueError('Each screen needs an Avana or Humagne-CD label')
        available,_,_,_,_,_=adapted_forecasts(u,np.where(known,values,np.nan),labels,True,mix)
        design=np.stack([available[n] for n in rule['components']]);w=rule['weights'][rule['bins']]
        learned=np.einsum('gm,mig->ig',w,design).astype('f4');fixed=available['source_project_both_shifts'];use_fixed=(labels=='Avana')[:,None]
        fit=np.where(use_fixed,fixed,learned).astype('f4')
        if not np.isfinite(fit).all():raise ValueError('Invalid numerical forecast')
        return dict(ids=ids,genes=u['genes'],fitness=fit,fixed=fixed,learned=learned,library=labels,
                    method=np.where(use_fixed[:,0],'project__both_shifts','control_fitted'),eligible=rule['eligible'],pilot=u['pilot'],measured_pilot=known)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('query',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    with np.load(args.query) as source,threadpool_limits(3):np.savez_compressed(args.output,**predict(args.model,source))
