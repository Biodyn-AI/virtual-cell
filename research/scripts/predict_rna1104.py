"""Reconstruct missing RNA from one log2 change profile with frozen models."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scripts.mask1092 import recover
from scripts.transfer1096 import MEMBERS, apply_weights, digest


def parse(text):
    def unique(pairs):
        record = dict(pairs)
        if len(pairs)!=len(record):
            raise ValueError('Repeated gene symbol')
        return record
    record = json.loads(text, object_pairs_hook=unique)
    if not isinstance(record,dict) or not record:
        raise ValueError('Expected one nonempty object mapping symbols to log2 changes')
    if not all(type(v) in (float,int) and math.isfinite(v) for v in record.values()):
        raise ValueError('Use finite numbers only and omit unmeasured genes')
    return record


def forecast(model, record, weights):
    with np.load(model,allow_pickle=False) as f:
        names = f['visible'].tolist()
        targets = f['hidden'].tolist()
        if not record.keys()<=set(names):
            raise ValueError('Use only the designated visible genes')
        q = np.array([[record.get(k,np.nan) for k in names]],dtype=float)
        trained = f['coeff'],f['size'],float(f['scale'])
        estimates = recover(f['a'],f['b'],q,{'complete':f['basis']},trained)
    estimates['row_mean'] = np.full((1,len(targets)),np.nanmean(q))
    estimates['zero'] = np.zeros_like(estimates['ridge'])
    def genes(values):
        return dict(zip(targets,values[0].tolist(),strict=True))
    return dict(observed=len(record),available=len(names),fixed=genes(estimates['fixed_complete']),
                transfer=genes(apply_weights(estimates,weights)),
                source_blend=genes(.7*estimates['prior_complete']+.3*estimates['ridge']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('profile',type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1]/'results'
    proof = json.loads((directory/'mask1092_checkpoint.json').read_text())
    weights = directory/'transfer1096_weights.json'
    if digest(args.checkpoint)!=proof['sha256']:
        parser.error('Expected the verified 1092 checkpoint')
    if digest(weights)!='907b54d37c4c6fcc1b4311026e07908b95b435bb78b1fca1e2a58616ee57c538':
        parser.error('The frozen source weights changed')
    recipe = json.loads(weights.read_text())
    if tuple(recipe['members'])!=MEMBERS:
        parser.error('The model order changed')
    try:
        predictions = forecast(args.checkpoint,parse(args.profile.read_text()),recipe['weights'])
    except (ValueError,OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(predictions,allow_nan=False))


if __name__=='__main__':
    main()
