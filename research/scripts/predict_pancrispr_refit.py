"""Predict historical-scale Chronos dependencies for a new labeled L200 landmark profile."""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from pancrispr_independent_refit import PARAMS, fit_one, hash_file


def prepare_pilot(train,expected,received,values,minimum_fraction=.9):
    expected=list(expected);received=list(received);values=np.asarray(values,dtype='f4')
    if len(set(received))!=len(received):raise ValueError('Duplicate landmark Entrez identifier')
    if values.ndim!=2 or len(received)!=values.shape[1]:raise ValueError('Pilot matrix differs from the labeled columns')
    if set(received)-set(expected):raise ValueError('Unknown pilot identifier')
    x=np.full((len(values),len(expected)),np.nan,dtype='f4')
    x[:,[expected.index(key) for key in received]]=values
    known=np.isfinite(x)
    if np.any(known.mean(1)<minimum_fraction):raise ValueError('Each row requires at least 90% landmark coverage')
    # Pre-imputed training rows retain the original per-gene median because every
    # missing entry was replaced with that same median during historical registration.
    return np.where(known,x,np.median(train,axis=0)).astype('f4')


def predict(archive,raw,output,targets,workers):
    receipt=archive.with_suffix('.json')
    if hash_file(archive)!=json.loads(receipt.read_text())['training_sha256']:raise ValueError('Frozen historical training archive checksum differs')
    if output.exists():raise FileExistsError(output)
    with np.load(archive) as source,np.load(raw) as future:
        train=source['train'];genes=source['genes'];where={key:i for i,key in enumerate(genes)}
        selection=list(genes) if targets is None else targets
        if not selection or len(set(selection))!=len(selection) or set(selection)-set(genes):raise ValueError('Unknown, empty or repeated target Entrez identifier')
        indices=[where[gene] for gene in selection];responses=source['y'][:,indices];columns=source['features'][indices];trees=source['tree_counts'][indices]
        query=prepare_pilot(train,source['pilot'].tolist(),future['pilot'].astype(str).tolist(),future['test_pilot'])
        ids=future['ids'].astype(str)
        if len(set(ids))!=len(query) or len(ids)!=len(query):raise ValueError('Forecast rows require unique sample identifiers')
    def target_fit(i):
        return fit_one(train,responses[:,i],query,columns[i],selection[i],{**PARAMS,'n_estimators':int(trees[i])})
    predictions=Parallel(n_jobs=workers,prefer='threads')(delayed(target_fit)(i) for i in range(len(selection)))
    np.savez_compressed(output,genes=selection,ids=ids,predictions=np.stack(predictions,axis=1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('training',type=Path);p.add_argument('query',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--targets',nargs='+',help='Optional subset of target Entrez identifiers');p.add_argument('--workers',type=int,default=1)
    args=p.parse_args();predict(args.training,args.query,args.output,args.targets,args.workers)
