"""Fit the registered glioma pilot models from an archive containing only permitted cells."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_goloco import predict_one
from pancrispr_landmark_data import STUDY as BROAD
from pancrispr_landmark_score import calibrations,output_fit
from pancrispr_physical_replication import fit_components

STUDY='2026-12-05-pancrispr-glioma-pilot'


def quantile_transfer(local_train,broad_train,query):
    transformed=np.empty_like(query,dtype=float)
    for j in range(query.shape[1]):
        historical=np.sort(local_train[np.isfinite(local_train[:,j]),j])
        target=broad_train[np.isfinite(broad_train[:,j]),j]
        if len(historical)<2 or len(target)<2:
            raise ValueError('Insufficient historical pilot range')
        distinct,start,count=np.unique(historical,return_index=True,return_counts=True)
        quantiles=(start+(count-1)/2)/(len(historical)-1)
        probability=np.interp(query[:,j],distinct,quantiles)
        transformed[:,j]=np.quantile(target,probability)
    return transformed


def supported_targets(pilot,features,available):
    return np.array([all(pilot[j] in available for j in indices if j>=0) and any(indices>=0) for indices in features])


def forest_bank(root,pilot,x,query,local_genes,y):
    # Read the fixed author feature lists in the same order used to replay the
    # original PC9, SK-MEL-2 and COLO 205 fixtures in the larger benchmark.
    ref=root/'analyses'/BROAD
    src=root/'source-archives'/BROAD
    archive=src/'ceres-infer.zip'
    if not archive.exists():
        archive=src/'directory-only.partial'
    demo=pd.read_csv(src/'PC9SKMELCOLO_L200_CERES_Features.csv')
    golden=pd.read_csv(src/'PC9SKMELCOLO_L200_CERES_Features_prediction.csv').set_index('gene')
    all_symbols=[s.split(' (')[0] for s in demo.feature]
    all_ids=[re.search(r'\((\d+)\)',s)[1] for s in demo.feature]
    with np.load(ref/'inputs.npz') as historical,np.load(ref/'project_all.npz') as project:
        primary_pilot=historical['pilot'].tolist()
        symbols=np.array([all_symbols[all_ids.index(g)] for g in primary_pilot])
        feature_table=project['features']
        supported=supported_targets(symbols,feature_table,set(pilot)) & np.isin(project['symbols'],local_genes)
        genes=project['symbols'][supported]
        features=feature_table[supported]
        keep=np.isin(pilot,symbols)
        broad=historical['train_pilot'][:,axis_map(symbols,pilot[keep])]
    if len(genes)<300:
        return genes,{},dict(minimum=300,eligible=len(genes))
    all_input=np.vstack([x,query])
    mapped=quantile_transfer(x[:,keep],broad,all_input[:,keep])
    forecasts=[]
    fixture=demo.drop(columns='feature').to_numpy(float).T
    errors=[]
    with zipfile.ZipFile(archive) as models:
        for g,idx in zip(genes,features):
            needed=symbols[idx[idx>=0]]
            original_columns=axis_map(np.array(all_symbols),needed)
            query_columns=axis_map(pilot[keep],needed)
            combined=np.vstack([fixture[:,original_columns],mapped[:,query_columns]])
            raw=models.read('ceres-infer/L200_models/model_rd10_'+g+'.pkl')
            prediction=predict_one(raw,combined)
            expected=golden.loc[g,[c+' (CERES Pred)' for c in demo.columns[1:]]].to_numpy(dtype=float)
            error=np.max(np.abs(prediction[:3]-expected))
            if error>2e-6:
                raise ValueError('Published verification fixture failed for '+g)
            errors.append(error)
            forecasts.append(prediction[3:])
    bank=np.asarray(forecasts).T
    cols=axis_map(local_genes,genes)
    calibrated=calibrations(bank[len(x):],output_fit(bank[:len(x)],y[:,cols]))
    return genes,{'goloco_'+name:value for name,value in calibrated.items()},dict(minimum=300,eligible=len(genes),max_fixture_error=float(max(errors)))


def freeze(root):
    study=root/'analyses'/STUDY
    inputs=study/'inputs.npz'
    receipt=json.loads((study/'input_receipt.json').read_text())
    if digest(inputs)!=receipt['sha256']:
        raise ValueError('Restricted training input fingerprint differs')
    if (study/'forecast_seal.json').exists():
        raise FileExistsError('Glioma forecasts already frozen')
    with np.load(inputs) as data:
        pilot,targets,train,ids,formats=(data[k] for k in ('pilot','targets','train','ids','formats'))
        x,y,q=(data[k] for k in ('train_pilot','train_y','test_pilot'))
    median=np.nanmedian(x,axis=0)
    if not np.isfinite(median).all() or set(train)&set(ids):
        raise ValueError('Invalid historical landmark or overlapping patients')
    x=np.where(np.isfinite(x),x,median)
    q=np.where(np.isfinite(q),q,median)
    # Every gene gets the mix of the same sixteen component families. The extra
    # published-feature control in the shared routine is discarded on this full bank.
    unused_control=np.zeros((len(targets),1),dtype=int)
    bank=fit_components(x,y,q,unused_control,train)
    del bank['published_features_ridge']
    files={}
    def save(name,genes,models):
        f=study/(name+'.npz')
        np.savez_compressed(f,genes=genes,ids=ids,formats=formats,methods=np.array(list(models)),
                            forecasts=np.stack(list(models.values())).astype('f4'))
        files[f.name]=digest(f)
    save('local',targets,bank)
    common,published,coverage=forest_bank(root,pilot,x,q,targets,y)
    if published:
        cols=axis_map(targets,common)
        save('published_common',common,{**{k:v[:,cols] for k,v in bank.items()},**published})
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),files=files,input_sha256=digest(inputs),patients=ids.tolist(),
              historical=len(train),pilot=len(pilot),targets=len(targets),published=coverage,model='project')
    (study/'forecast_seal.json').write_text(json.dumps(seal,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    with threadpool_limits(3):
        freeze(parser.parse_args().root)
