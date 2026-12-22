"""Re-rank a continuous gene-effect forecast by its standardized distance from depletion."""
import argparse
from pathlib import Path
import numpy as np


def rank(params,query,cap=.1,budget=100):
    genes=params['genes']
    supplied=np.asarray(query['genes']).astype(str)
    ids=query['ids']
    libraries=query['library']
    effects=query['effects']
    if len(set(supplied))!=len(supplied) or len(set(ids))!=len(ids) or set(genes)-set(supplied):
        raise ValueError('Unique sample and gene IDs and all required target genes are needed')
    if effects.shape!=(len(ids),len(supplied)) or len(libraries)!=len(ids):
        raise ValueError('Sample and target axes differ')
    by_gene={g:i for i,g in enumerate(supplied)}
    by_lab={k:i for i,k in enumerate(params['libraries'])}
    if set(libraries)-set(by_lab):
        raise ValueError('Some samples lack an available library calibration')
    values=effects[:,[by_gene[g] for g in genes]]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite input gene effect')
    sd=params['sd'][[by_lab[lib] for lib in libraries]]
    scores=(-.5-values)/sd
    kept=params['prevalence']<=cap
    if budget>kept.sum() or budget<1:
        raise ValueError('Nomination budget exceeds the eligible measured targets')
    return scores,genes[kept][np.argsort(-scores[:,kept],axis=1,kind='stable')[:,:budget]]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scales',type=Path)
    parser.add_argument('query',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cap',type=float,choices=(.1,.25,.5),default=.1)
    args=parser.parse_args()
    with np.load(args.scales) as model,np.load(args.query) as inputs:
        score,targets=rank(model,inputs,args.cap)
        np.savez_compressed(args.output,ids=inputs['ids'],genes=model['genes'],priority=score,top100=targets)
