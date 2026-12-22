"""Audit the RNA proximity of F147T to expression profiles used by its frozen predictors."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from f147t_colon_forecast import STUDY, FIT
from organoid_trplet_score import axis_map


def nearest(query, reference, labels, genes):
    nrank=rankdata(query,axis=1)
    nrank-=nrank.mean(axis=1,keepdims=True)
    nrank/=np.linalg.norm(nrank,axis=1,keepdims=True)
    correlations=[]
    for start in range(0,len(reference),32):
        ranks=rankdata(reference[start:start+32],axis=1)
        ranks-=ranks.mean(axis=1,keepdims=True)
        ranks/=np.linalg.norm(ranks,axis=1,keepdims=True)
        correlations.append(nrank@ranks.T)
    rho=np.concatenate(correlations,axis=1)
    return dict(samples=len(labels),genes=len(genes),states=[dict(nearest=str(labels[arg]),max_spearman=float(row[arg]),
        median=float(np.median(row)),p95=float(np.quantile(row,.95))) for row,arg in zip(rho,rho.argmax(1))])


def audit(root):
    a=root/'analyses'; study=a/STUDY; missing=json.loads((study/'query.json').read_text())['missing']
    with np.load(study/'query.npz') as q:
        genes=q['genes'];expression=np.log2(1+q['tpm'][:2])
    def check(reference,ref_genes,labels):
        keep=np.isin(ref_genes,genes)&~np.isin(ref_genes,missing)
        axis=ref_genes[keep]
        return nearest(expression[:,axis_map(genes,axis)],reference[:,keep],labels,axis)
    report={}
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as b,np.load(a/FIT/'training.npz') as f:
        for name,x,keys in [('broad1046','lx','line_ids'),('sanger100','ox','org_patients')]:
            report[name]=check(b[x],b['genes'],b[keys])
        take=axis_map(b['ids'],f['cal_models']);report['broad40']=check(b['qx'][take],b['genes'],b['ids'][take])
    with np.load(a/'2026-12-05-organoid-trplet/train.npz') as b:
        report['trplet1121']=check(b['x'],b['features'],b['lines'])
    (study/'rna_neighbors.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);audit(p.parse_args().root)
