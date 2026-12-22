"""Predict Chronos gene effects with a fixed, library-specific choice of estimator."""
import argparse
import json
from pathlib import Path
import numpy as np

RULE={'Avana':'project__both_shifts','Humagne-CD':'symmetric_unrestricted_fitted'}


def method_names(labels):
    unknown=set(labels)-set(RULE)
    if unknown:raise ValueError('Unknown library: '+str(sorted(unknown)))
    return np.array([RULE[label] for label in labels])


def route_existing(labels,names,bank):
    methods=method_names(labels)
    names=list(names)
    if len(set(names))!=len(names) or bank.ndim!=3 or bank.shape[:2]!=(len(names),len(methods)):
        raise ValueError('Forecast axes disagree')
    return bank[[names.index(k) for k in methods],np.arange(len(labels))],methods


def predict(model,query,archive,workers,targets=None):
    from predict_pancrispr_library import infer
    from predict_pancrispr_union import predict as union
    from pancrispr_independent_refit import hash_file
    with np.load(model/'parameters.npz') as z,np.load(model/'calibration.npz') as c:
        base={k:z[k] for k in z.files};cal={k:c[k] for k in c.files}
    manifest=json.loads((model/'parameters.json').read_text())
    for fname in ('parameters.npz','calibration.npz'):
        if hash_file(model/fname)!=manifest['files'][fname]:raise ValueError('Changed frozen file '+fname)
    ids=query['ids'];labels=query['library'];genes=base['genes'];pilot=query['pilot'];values=query['fitness']
    if ids.ndim!=1 or len(np.unique(ids))!=len(ids) or labels.shape!=ids.shape or values.shape!=(len(ids),len(pilot)):
        raise ValueError('Invalid sample or landmark axes')
    if targets is None:targets=genes
    pos={g:i for i,g in enumerate(genes)}
    if len(targets)==0 or len(set(targets))!=len(targets) or not set(targets)<=set(pos):raise ValueError('Invalid target IDs')
    positions=[pos[g] for g in targets];methods=method_names(labels)
    output=np.empty((len(ids),len(targets)),dtype='f4');measured=np.empty((len(ids),len(base['pilot'])),dtype=bool)
    for lib in sorted(set(labels)):
        rows=np.flatnonzero(labels==lib)
        q=dict(ids=ids[rows],library=labels[rows],fitness=values[rows],pilot=pilot)
        if lib=='Avana':
            ordered,pred,known=infer(base,cal,q,RULE[lib]);np.testing.assert_array_equal(ordered,q['ids'])
            output[rows]=pred[:,positions];measured[rows]=known
        else:
            if archive is None:raise ValueError('The published forest archive is required for Humagne-CD')
            pred=union(model,q,archive,workers=workers,targets=targets)
            np.testing.assert_array_equal(pred['ids'],q['ids']);np.testing.assert_array_equal(pred['genes'],targets)
            output[rows]=pred['fitness'];measured[rows]=pred['measured_pilot']
    if not np.isfinite(output).all():raise ValueError('Nonfinite numerical forecast')
    return dict(ids=ids,genes=np.array(targets),symbols=base['symbols'][positions],fitness=output,library=labels,
                 method=methods,pilot=base['pilot'],measured_pilot=measured,eligible=cal['eligible'][positions])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('query',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--archive',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--targets',nargs='+')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    with np.load(args.query) as query:
        np.savez_compressed(args.output,**predict(args.model,query,args.archive,args.workers,args.targets))
