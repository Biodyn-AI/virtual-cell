"""Score frozen blind forecasts using the two held repeat organoid screens."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_batch_transfer import CULTURES, IDS, REFERENCES
from organoid_fitness_assay_score import differences


def score(folder, assay, chromosome_map):
    seal=json.loads((folder/'seal.json').read_text())
    for name,expected in seal['files'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Forecast file changed: {name}')
    table=pd.read_csv(assay).set_index('gene',verify_integrity=True)
    chrom=pd.read_csv(chromosome_map,sep='\t',usecols=['Symbol','chromosome'])
    chrom=chrom.drop_duplicates('Symbol',keep=False).set_index('Symbol').chromosome
    report={'assay_sha256':hashlib.sha256(assay.read_bytes()).hexdigest(),'endpoints':{}}
    for ref in REFERENCES:
        cols=[name+'.batch2.'+ref for name in CULTURES[1:]]
        for budget in ('rna','pilot','full'):
            with np.load(folder/f'{ref}_{budget}.npz') as bank:
                pred,genes,names,ids=[bank[k] for k in ('predictions','genes','methods','ids')]
            if ids.tolist()!=list(IDS[1:]) or set(genes)&set(seal['pilot_genes']):
                raise ValueError('Forecast axes disagree with the seal')
            observed=table.loc[genes,cols].to_numpy(dtype=float).T
            valid=np.all(np.isfinite(observed),axis=0)&np.all(np.isfinite(pred),axis=(0,1))
            pred=pred[:,:,valid].astype(float)
            observed=observed[:,valid]
            measures={key:differences(observed,v) for key,v in zip(names,pred)}
            loss=abs(pred-observed).mean(1)
            blocks=chrom.reindex(genes[valid]).astype(str).to_numpy()
            canonical=[str(i) for i in range(1,23)]+['X','Y']
            indices=[np.flatnonzero(blocks==n) for n in canonical if n in blocks]
            sizes=np.array([len(j) for j in indices])
            total=np.stack([loss[:,j].sum(1) for j in indices],axis=1)
            rng=np.random.default_rng(907)
            w=rng.multinomial(len(sizes),np.full(len(sizes),1/len(sizes)),2000)
            resampled=(total@w.T)/(w@sizes)
            i=names.tolist().index('source_residual_mixture')
            comparators=[k for k,n in enumerate(names) if 'mixture' not in n]
            gap=resampled[comparators].min(0)-resampled[i]
            report['endpoints'][f'{ref}_{budget}']={
                'genes':int(valid.sum()),'reference':ref,'methods':measures,'chromosome_genes':int(sizes.sum()),
                'source_residual_gain_vs_best_baseline_chromosome_95':np.quantile(gap,[.025,.975]).tolist()}
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','assay','chromosome_map','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(score(args.folder,args.assay,args.chromosome_map),indent=2,allow_nan=False)+'\n')
