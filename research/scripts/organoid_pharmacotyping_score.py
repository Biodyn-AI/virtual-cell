"""Score frozen organoid drug forecasts, using donor and drug as evaluation units."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from organoid_pharmacotyping import ranks
from organoid_fitness_assay_score import correlation


def truth(source,folder,cohort):
    if cohort=='japan':
        return pd.read_csv(folder/'japan_outcomes.csv').groupby('id')[['5-FU','Oxaliplatin','SN-38']].mean()
    if cohort!='shanghai':raise ValueError('Unknown cohort')
    screen=pd.read_excel(source/'41467_2022_29857_MOESM11_ESM.xlsx',header=1,index_col=0)
    return screen.loc[['5-FU','OXA']].T.rename(columns={'OXA':'Oxaliplatin'})


def evaluate(y,p):
    per_drug=[]
    for actual,forecast in zip(y.T,p.T):
        ok=np.isfinite(actual)
        per_drug.append(dict(n=int(ok.sum()),mae=float(np.mean(abs(actual[ok]-forecast[ok]))),
                             spearman=correlation(rankdata(actual[ok]),rankdata(forecast[ok]))))
    return dict(per_drug=per_drug,mae=float(np.mean([m['mae'] for m in per_drug])),
                spearman=float(np.mean([m['spearman'] for m in per_drug])))


def score(source,folder,cohort):
    seal=json.loads((folder/'seal.json').read_text())['cohorts'][cohort]
    path=folder/(cohort+'_forecast.npz')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=seal['sha256']:raise ValueError('Forecast seal changed')
    with np.load(path) as bank:
        ids,names,methods,p=[bank[k] for k in ('ids','targets','methods','forecasts')]
    if ids.tolist()!=seal['ids']:raise ValueError('Sample list differs')
    table=truth(source,folder,cohort).loc[ids]
    valid=[n for n in names if n in table and table[n].notna().sum()>=5]
    y=ranks(table[valid])
    if len(valid)==0:raise ValueError('No eligible drug outcomes')
    forecasts=p[:,:,[names.tolist().index(n) for n in valid]]
    scores={n:evaluate(y,v) for n,v in zip(methods,forecasts)}
    costs=np.abs(forecasts-y)
    w=np.random.default_rng(864).multinomial(len(ids),np.full(len(ids),1/len(ids)),4000)
    den=w@np.isfinite(y)
    w=w[np.all(den>0,axis=1)]
    boot=np.mean((w@np.nan_to_num(costs))/(w@np.isfinite(y)),axis=2)
    i=methods.tolist().index('pooled_drug_ridge')
    advantage=np.min(np.delete(boot,i,axis=0),axis=0)-boot[i]
    return dict(patients=len(ids),drugs=valid,methods=scores,source_ridge_gain_over_strongest_mae_95=np.quantile(advantage,[.025,.975]).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','folder'):
        parser.add_argument(key,type=Path)
    parser.add_argument('cohort',choices=['shanghai','japan'])
    args=parser.parse_args()
    (args.folder/(args.cohort+'_scores.json')).write_text(json.dumps(score(args.source,args.folder,args.cohort),indent=2,allow_nan=False)+'\n')
