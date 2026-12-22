"""A fixed six-model blend on an independently acquired cancer cell line proteomics study."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy import linalg

from multitask_protein import bootstrap, sha
from superiority_protein import normalized_pilots, train
from superiority_protein_external import calibrate, concordance, normal_name
from superiority_protein_gluc import METHODS,target_weights


def prepare(folder,old):
    import pandas as pd
    d=folder/'shi';d.mkdir(exist_ok=True)
    s=pd.read_excel(folder/'eligibility/shi_cells.xlsx',sheet_name='Cell line Category');m=pd.read_csv(old/'source/Model.csv').set_index('ModelID')
    rx=pd.read_csv(folder/'source/CCLE_RPPA_20181003.csv',index_col=0);a=np.load(folder/'rppa/inputs.npz');e=np.load(folder/'external/inputs.npz')
    cohort=s.join(m[['PatientID','CCLEName','EngineeredModel','ModelType']],on='ModelID');old_roster=pd.read_csv(old/'cohort.tsv',sep='\t')
    excluded=set(cohort.PatientID.dropna());unknown=set(cohort.loc[cohort.ModelID.isna(),'Cell line'].map(normal_name))
    for row in m.dropna(subset=['CCLEName','PatientID']).itertuples():
        if unknown&{normal_name(row.CellLineName),normal_name(row.StrippedCellLineName),normal_name(row.CCLEName.split('_')[0])}:excluded.add(row.PatientID)
    known=set(a['history'])|set(a['aux'])|set(a['donor'])|set(e['donor'])|set(old_roster.PatientID)
    cohort=cohort[cohort.CCLEName.isin(rx.index)&cohort.EngineeredModel.isna()&(cohort.ModelType=='Cell Line')].drop_duplicates('PatientID',keep=False).copy()
    cohort['new_to_project']=~cohort.PatientID.isin(known);prior=cohort.loc[~cohort.new_to_project,'PatientID'].to_list()
    order=sorted(prior,key=lambda k:hashlib.sha256(('shi-denominator-v1/'+k).encode()).digest());cohort['calibration']=cohort.PatientID.isin(order[:len(order)//3]);cohort.to_csv(d/'cohort.tsv',sep='\t',index=False)
    h=~np.isin(a['history'],list(excluded));aux=~np.isin(a['aux'],list(excluded));sec=~np.isin(a['donor'],list(excluded))
    df={k:a[k][h] for k in ('x','y','t','folds','batches','z','history')};df.update({k:a[k][aux] for k in ('ay','at','az','aux')})
    df.update(xt=np.vstack([a['xt'][sec],rx.loc[cohort.CCLEName,a['pilot']].to_numpy()]),tt=np.r_[a['tt'][sec],cohort.OncotreeLineage.to_numpy(dtype=str)],
              hy=np.load(folder/'rppa/held.npz')['y'][sec],h2=a['donor'][sec],donor=cohort.PatientID.to_numpy(dtype=str),original=cohort['Cell line'].to_numpy(dtype=str),
              new=cohort.new_to_project.to_numpy(bool),cal=cohort.calibration.to_numpy(bool),target=a['target'],pilot=a['pilot'])
    subsets=[set(df[k]) for k in ('history','aux','h2','donor')]
    assert sum(map(len,subsets))==len(set.union(*subsets))
    np.savez_compressed(d/'inputs.npz',**df);print('four mutually disjoint sets',list(map(len,subsets)),'new',df['new'].sum(),'calibration',df['cal'].sum())


def fit(handle,output):
    a=np.load(handle);source=io.BytesIO();handle.seek(0);train(handle,source);source.seek(0);first=np.load(source)
    n=len(a['h2']);p={k:first[k][n:] for k in first.files if k not in ('weight_names','weight_values','direct_names','direct_values')}
    hist=np.stack([first[k][:n] for k in METHODS]);bank=np.stack([p[k] for k in METHODS]);pooled,w,loss=target_weights(hist,a['hy'])
    best=np.argmin(np.mean(loss/np.nanstd(a['hy'],axis=0),axis=1));local=np.argmin(loss,axis=0)
    p.update(target_meta=np.einsum('mt,mnt->nt',w,bank),pooled_meta=np.einsum('m,mnt->nt',pooled,bank),chosen_one=bank[best],
             chosen_by_target=bank[local,:,np.arange(bank.shape[2])].T,equal_meta=bank.mean(axis=0))
    np.savez_compressed(output,**p)


def measured(sheet,original,cal,targets):
    idcol=sheet.columns[0];table=sheet.drop_duplicates(idcol,keep=False).set_index(idcol)
    # The paper describes minimum-value imputation in a downstream analysis.
    # Shared numeric detection floors are missing, independent of evaluated model.
    minimum=table.min(axis=0);floor=table.eq(minimum,axis=1);count=floor.sum(axis=0)
    active=(count>=20)&(count>=.01*table.count(axis=0));table=table.mask(floor&active).reindex(targets)
    columnsets=[[k for k in table if k.rsplit('_',1)[0]==label] for label in original]
    assert all(columnsets)
    control=[k for cs,active in zip(columnsets,cal) if active for k in cs]
    linear=bool(np.nanmedian(table.loc[:,control].to_numpy(dtype=float))>1000)
    def rep_avg(part):
        values=table[part].to_numpy(dtype=float)
        if linear:
            with np.errstate(divide='ignore',invalid='ignore'):values=np.where(values>0,np.log2(values),np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            return np.nanmedian(values,axis=1)
    return (np.array([rep_avg(cs) for cs in columnsets]),np.array([rep_avg(cs[:1]) for cs in columnsets]),
            np.array([rep_avg(cs[1:]) for cs in columnsets]),linear,int(count[active].sum()))


def score(folder):
    import pandas as pd
    d=folder/'shi';receipt=json.loads((d/'seal.json').read_text());assert all(sha(d/k)==v for k,v in receipt.items())
    a=np.load(d/'inputs.npz');f=dict(np.load(d/'forecasts.npz'));cal=a['cal'];h=~cal;n=len(a['h2']);xt=a['xt'][n:];tt=a['tt'][n:]
    for k,v in np.load(d/'mofa.npz').items():f[k]=v[n:]
    truth,rep1,rep23,linear,removed=measured(pd.read_excel(folder/'eligibility/shi_proteins.xlsx',sheet_name='Total proteins'),a['original'],cal,a['target'])
    yy=truth[cal];use=np.isfinite(yy).sum(0)>=4;yy=yy[:,use];sd=np.maximum(np.nanstd(yy,axis=0),.1);v=truth[h][:,use]
    pred={k:calibrate(p[cal][:,use].astype(float),yy,p[h][:,use].astype(float)) for k,p in f.items()};mu=np.nanmean(yy,axis=0)
    pred['local_mean']=np.broadcast_to(mu,v.shape);pred['local_median']=np.broadcast_to(np.nanmedian(yy,axis=0),v.shape)
    x,q=normalized_pilots(xt[cal],xt[h],False);dy=np.nan_to_num(yy-mu)/np.maximum(.3,np.isfinite(yy).mean(0))
    for reg in (1,5,20):pred['local_ridge_'+str(reg)]=mu+(q@x.T/x.shape[1])@linalg.solve(x@x.T/x.shape[1]+reg*np.eye(len(x)),dy,assume_a='pos')
    models=list(pred);idx=models.index('equal_meta');others=[i for i in range(len(models)) if i!=idx]
    losses=np.array([np.nanmean(abs(p-v)/sd,axis=1) for p in pred.values()]);arms={}
    for name,take in [('all',np.ones(h.sum(),bool)),('new_families',a['new'][h]),('known_families',~a['new'][h])]:
        loss=losses[:,take];mae=loss.mean(1);bi=min(others,key=lambda j:mae[j]);groups=a['donor'][h][take];cmp={}
        for k in ('previous_specialist','augmented_direct_stack','transfer_stack','target_meta',models[bi]):
            j=models.index(k);cmp[k]=dict(gain=float(mae[j]-mae[idx]),ci95=bootstrap(loss,groups,idx,[j]))
        arms[name]=dict(n=int(take.sum()),measured=int(np.isfinite(v[take]).sum()),mae=dict(zip(models,mae.tolist())),best=models[bi],comparisons=cmp,ci_reselected=bootstrap(loss,groups,idx,others))
    ranking=np.isfinite(truth).sum(0)>=5;repmask=np.isfinite(rep1)&np.isfinite(rep23);good=repmask.sum(0)>=5;common=np.where(repmask,rep23,np.nan)
    info=dict(calibration=int(cal.sum()),proteins=int(use.sum()),rank_targets=int(ranking.sum()),linear_log_transformed=linear,source_floor_entries_removed=removed,donors=len(h),
       historical=[len(a['history']),len(a['aux']),len(a['h2'])],arms=arms,within_lineage=concordance(f['equal_meta'][:,ranking],truth[:,ranking],tt),ordering=concordance(f['equal_meta'][:,ranking],truth[:,ranking]),
       matched_replicate_targets=int(good.sum()),measured_replicate_order=concordance(rep1[:,good],common[:,good]),matched_forecast_order=concordance(f['equal_meta'][:,good],common[:,good]))
    np.savez_compressed(d/'calibrated.npz',truth=v,scale=sd,target=a['target'][use],donor=a['donor'][h],**pred)
    (d/'scores.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n');print({k:(v['n'],v['mae']['equal_meta'],v['best'],v['comparisons']) for k,v in arms.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','stream','seal','score'));parser.add_argument('folder',type=Path,nargs='?');parser.add_argument('--old',type=Path);args=parser.parse_args()
    if args.stage=='prepare':prepare(args.folder,args.old)
    elif args.stage=='stream':fit(io.BytesIO(sys.stdin.buffer.read()),sys.stdout.buffer)
    elif args.stage=='seal':
        d=args.folder/'shi';(d/'seal.json').write_text(json.dumps({k:sha(d/k) for k in ('inputs.npz','forecasts.npz','cohort.tsv','mofa.npz')},indent=2)+'\n')
    else:score(args.folder)
