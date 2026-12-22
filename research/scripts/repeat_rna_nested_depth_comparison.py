"""Compare both frozen input depths against both receiving depths on the same Vienna genes."""
import argparse
import json
from pathlib import Path

import numpy as np


def load_study(study):
    with np.load(study/'issued.npz') as predictions, np.load(study/'held/counts.npz') as measured:
        row = {g:i for i,g in enumerate(measured['genes'])}
        genes = predictions['ids']
        order = [row[g] for g in genes]
        pooled = measured['counts'][order].sum(axis=1)
        target = np.divide(pooled[:,0], pooled[:,1], out=np.full(len(pooled), np.nan), where=pooled[:,1]>0)
        return genes, measured['chrom'][order], target, dict(zip(predictions['names'], predictions['values'].T))


def compare(studies):
    sets = {lab:load_study(path) for lab,path in studies.items()}
    common = np.intersect1d(sets['initial'][0], sets['deeper'][0])
    align = {}
    for key,(genes,chrom,y,methods) in sets.items():
        where = {g:i for i,g in enumerate(genes)}
        indices = [where[g] for g in common]
        align[key] = (chrom[indices],y[indices],{n:v[indices] for n,v in methods.items()})
    np.testing.assert_array_equal(align['initial'][0],align['deeper'][0])
    keep = np.isfinite(align['initial'][1]) & np.isfinite(align['deeper'][1])
    output = {}
    for inputs,(_,_,forecasts) in align.items():
        for target,(_,truth,_) in align.items():
            output[inputs+' inputs / '+target+' target'] = {name:float(np.abs(forecasts[name][keep]-truth[keep]).mean())
                for name in ('carry','physical','ridge_residual','ridge_direct')}
    return dict(common_eligible=len(common),measured_both=int(keep.sum()),chromosomes=len(np.unique(align['deeper'][0][keep])),
                scores=output,observed_mean_absolute_difference_between_depths=float(np.abs(align['initial'][1][keep]-align['deeper'][1][keep]).mean()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial',type=Path)
    parser.add_argument('deeper',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare({'initial':args.initial,'deeper':args.deeper}),indent=2)+'\n')

