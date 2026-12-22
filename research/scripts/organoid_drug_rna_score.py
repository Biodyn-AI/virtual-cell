"""Compare sealed basal-RNA forecasts with pancreatic organoid drug-response ranks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_pharmacotyping import ranks
from organoid_pharmacotyping_score import evaluate
from organoid_trplet import digest


def weighted_spearman(actual, forecast, weights):
    """Exact midrank correlation for each repeated-patient bootstrap sample."""
    def normalized_ranks(vector):
        x = vector[:,None]
        midpoint = weights @ ((x<vector) + .5*(x==vector))
        total = weights.sum(1,keepdims=True)
        return midpoint - total/2
    a = normalized_ranks(actual)
    b = normalized_ranks(forecast)
    scale = np.sqrt((weights*a*a).sum(1)*(weights*b*b).sum(1))
    return np.divide((weights*a*b).sum(1), scale, out=np.zeros(len(weights)), where=scale>1e-10)


def summaries(actual, forecasts, drug_names):
    n = len(actual)
    weights = np.vstack([np.ones(n),np.random.default_rng(5352).multinomial(n,[1/n]*n,4000)])
    weights = weights[np.all(weights @ np.isfinite(actual)>0,axis=1)]
    methods = {}
    errors, correlations = [], []
    for name,p in forecasts.items():
        metrics = evaluate(actual,p)
        metrics['rank_only_mae'] = evaluate(actual,ranks(p))['mae']
        metrics['per_drug'] = dict(zip(drug_names,metrics['per_drug']))
        methods[name] = metrics
        err, corr = [], []
        for a,b in zip(actual.T,p.T):
            ok = np.isfinite(a)
            w = weights[:,ok]
            err.append(w@abs(a[ok]-b[ok])/w.sum(1))
            corr.append(weighted_spearman(a[ok],b[ok],w))
        errors.append(np.mean(err,axis=0))
        correlations.append(np.mean(corr,axis=0))
    errors, correlations = np.asarray(errors),np.asarray(correlations)
    i = list(forecasts).index('registered_blend')
    keep = np.arange(len(forecasts)) != i
    def interval(v):
        return dict(gain=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist())
    gain = errors[keep].min(0)-errors[i]
    rho = correlations[i]-correlations[keep].max(0)
    ablations = {name:dict(mae=interval(errors[j]-errors[i]),spearman=interval(correlations[i]-correlations[j]))
                 for j,name in enumerate(forecasts) if name.startswith('without_')}
    comparisons = {}
    for candidate in ('registered_blend','rederived_blend','pilot_pooled_drug_ridge'):
        if candidate not in forecasts:
            continue
        idx = list(forecasts).index(candidate)
        comparisons[candidate] = {name:dict(mae=interval(errors[j]-errors[idx]),
                                            spearman=interval(correlations[idx]-correlations[j]))
                                  for j,name in enumerate(forecasts) if name!=candidate}
    return dict(models=n,drugs=drug_names,methods=methods,
                registered_gain_over_strongest=dict(mae=interval(gain),spearman=interval(rho)),
                registered_gain_over_ablation=ablations,paired_method_gains=comparisons)


def score(source, folder, pilots):
    receipt = json.loads((folder/'seal.json').read_text())
    forecast_file = folder/receipt['file']
    if digest(forecast_file)!=receipt['sha256']:
        raise ValueError('RNA forecasts differ from seal')
    with np.load(forecast_file) as bank:
        ids, drugs, names, matrix = (bank[k] for k in ['ids','drugs','methods','forecasts'])
    pilot_receipt = json.loads((pilots/'seal.json').read_text())['cohorts']['shanghai']
    pilot_file = pilots/'shanghai_forecast.npz'
    if digest(pilot_file)!=pilot_receipt['sha256'] or ids.tolist()!=pilot_receipt['ids']:
        raise ValueError('Pilot forecasts or RNA/pilot sample roster differ')
    with np.load(pilot_file) as bank:
        if not np.array_equal(bank['ids'],ids):
            raise ValueError('Differing forecasts sample order')
        targets, other, pilot = (bank[k] for k in ['targets','methods','forecasts'])
    table_path = source/'41467_2022_29857_MOESM11_ESM.xlsx'
    table = pd.read_excel(table_path,sheet_name='Sheet1',header=1,index_col=0)
    if not table.index.is_unique or not table.columns.is_unique:
        raise ValueError('Ambiguous receiving response table')
    rows = ['GEM','PTX','5-FU','OXA']
    if drugs.tolist()!=['Gemcitabine','Paclitaxel','5-FU','Oxaliplatin']:
        raise ValueError('Frozen named compounds differ from source table')
    values = table.loc[rows,ids].T.to_numpy(dtype=float)
    actual = ranks(values)
    all_rna = dict(zip(names,matrix))
    held_drugs = ['5-FU','Oxaliplatin']
    ix = [list(drugs).index(g) for g in held_drugs]
    jx = [list(targets).index(g) for g in held_drugs]
    joint = {n:p[:,ix] for n,p in all_rna.items()}
    joint.update({'pilot_'+n:p[:,jx] for n,p in zip(other,pilot)})
    return dict(source_table_sha256=digest(table_path),rna_sha256=receipt['sha256'],
                pilot_sha256=pilot_receipt['sha256'],four_drug_rna=summaries(actual,all_rna,drugs.tolist()),
                two_held_compounds=summaries(actual[:,ix],joint,held_drugs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['source','folder','pilots']:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    report=score(args.source,args.folder,args.pilots)
    (args.folder/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
