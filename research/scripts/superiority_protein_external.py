"""Score source-trained proteome predictors against independently gathered clinical cell-line proteomes."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy import linalg

from multitask_protein import bootstrap, median_corr, sha
from superiority_protein import normalized_pilots


def calibration_split(panel, donors):
    order=sorted(range(len(donors)), key=lambda i: hashlib.sha256(
        f'frejno-protein-cal-v1/{panel}/{donors[i]}'.encode()).digest())
    count=max(6,len(donors)//3) if len(donors)>=12 else len(donors)//3
    chosen=np.zeros(len(donors),dtype=bool)
    chosen[order[:count]]=True
    return chosen


def normal_name(label):
    return re.sub('[^A-Z0-9]','',str(label).upper())


def prepare(folder,old):
    import pandas as pd
    import openpyxl
    source=folder/'source'
    root=folder/'external'
    root.mkdir(exist_ok=True)
    model=pd.read_csv(old/'source/Model.csv')
    model=model[(model.ModelType=='Cell Line') & model.EngineeredModel.isna()].dropna(
        subset=['PatientID','CCLEName','OncotreeLineage'])
    lookup={}
    for row in model.itertuples():
        for label in (row.CellLineName,row.StrippedCellLineName,row.CCLEName.split('_')[0]):
            lookup.setdefault(normal_name(label),set()).add(row.ModelID)
    model=model.set_index('ModelID')
    w=openpyxl.load_workbook(source/'frejno_proteins.xlsx',read_only=True,data_only=True)
    rppa=pd.read_csv(source/'CCLE_RPPA_20181003.csv',index_col=0)
    a=dict(np.load(folder/'rppa/inputs.npz'))
    rows=[]; excluded=set()
    for panel in ('NCI60','CRC65'):
        headers=list(next(w[panel+' Trypsin'].values))
        for label in headers[1:]:
            found=lookup.get(normal_name(label),set())
            for key in found:excluded.add(model.at[key,'PatientID'])
            if len(found)==1:
                key=next(iter(found)); m=model.loc[key]
                if m.CCLEName in rppa.index:
                    rows.append(dict(panel=panel,original=label,ModelID=key,PatientID=m.PatientID,
                                     CCLEName=m.CCLEName,tissue=m.OncotreeLineage))
    w.close()
    cohort=pd.DataFrame(rows).drop_duplicates(['panel','PatientID'],keep=False).reset_index(drop=True)
    cohort['calibration']=False
    for pane in ('NCI60','CRC65'):
        use=cohort.panel==pane
        cohort.loc[use,'calibration']=calibration_split(pane,cohort.loc[use,'PatientID'].to_numpy())
    cohort.to_csv(root/'cohort.tsv',sep='\t',index=False)
    history=~np.isin(a['history'],list(excluded));aux=~np.isin(a['aux'],list(excluded))
    d={k:a[k][history] for k in ('x','y','t','folds','batches','z','history')}
    d.update({k:a[k][aux] for k in ('ay','at','az','aux')})
    d.update(pilot=a['pilot'],target=a['target'],bridge=a['bridge'],
             xt=rppa.loc[cohort.CCLEName,a['pilot']].to_numpy(dtype=float),tt=cohort.tissue.to_numpy(dtype=str),
             donor=cohort.PatientID.to_numpy(dtype=str), panel=cohort.panel.to_numpy(dtype=str),cal=cohort.calibration.to_numpy(bool),
             original=cohort.original.to_numpy(dtype=str))
    if (set(d['history'])|set(d['aux']))&set(d['donor']):raise ValueError('Historical reference overlap')
    np.savez_compressed(root/'inputs.npz',**d)
    print(cohort.groupby(['panel','calibration']).size(),len(d['x']),len(d['ay']),flush=True)


def observed(workbook,panel,names,targets,enzyme="Trypsin"):
    annotations=iter(workbook['Annotation '+panel+' '+enzyme].values)
    header=list(next(annotations));idx=header.index('ID');major=header.index('Majority protein IDs')
    want=set(targets)
    match={}
    count={}
    for row in annotations:
        label=row[major]
        if label in want:
            count[label]=count.get(label,0)+1
            match[row[idx]]=label
    rows=iter(workbook[panel+' '+enzyme].values);hdr=list(next(rows))
    positions=[hdr.index(n) for n in names]
    index={k:i for i,k in enumerate(targets)}
    y=np.full((len(positions),len(targets)),np.nan)
    seen=set()
    for row in rows:
        accession=match.get(row[0])
        if accession is not None and count[accession]==1:
            # The NCI60 trypsin sheet appends 1,400 repeated IDs with entirely
            # empty measurements. Only rows with an actual number are observations.
            if not any(isinstance(v,(int,float)) for v in row[1:]):
                continue
            # Multiple populated rows would have ambiguous measurements.
            if row[0] in seen:
                y[:,index[accession]]=np.nan
            else:
                y[:,index[accession]]=[float(row[j]) if isinstance(row[j],(int,float)) else np.nan for j in positions]
                seen.add(row[0])
    return y


def concordance(p,y,labels=None):
    n=len(p); good=np.zeros(y.shape[1]); count=np.zeros(y.shape[1])
    for i in range(n-1):
        ids=np.arange(i+1,n)
        if labels is not None: ids=ids[labels[ids]==labels[i]]
        if not len(ids): continue
        dy=y[i]-y[ids]; dp=p[i]-p[ids]
        live=np.isfinite(dy)&np.isfinite(dp)&(dy!=0)
        good+=np.where(live,(dy*dp>0)+.5*(dp==0),0).sum(axis=0);count+=live.sum(axis=0)
    valid=count>0
    return float((good[valid]/count[valid]).mean()) if valid.any() else None


def calibrate(p,y,q):
    # Regression is defined in calibration-only SD units and shrunk across proteins.
    with np.errstate(divide='ignore',invalid='ignore'):
        valid=np.isfinite(y)
        yc=np.nanmean(y,axis=0); ys=np.maximum(np.nanstd(y,axis=0),.1)
        pc=np.nanmean(np.where(valid,p,np.nan),axis=0)
        ps=np.maximum(np.nanstd(np.where(valid,p,np.nan),axis=0),1e-8)
        x=np.where(valid,(p-pc)/ps,0)
        target=np.nan_to_num((y-yc)/ys)
        xx=(x*x).sum(0); xy=(x*target).sum(0)
        pooled=np.clip(xy.sum()/max(xx.sum(),1e-12),0,2)
        beta=np.clip((xy+10*pooled)/(xx+10),0,2)
        return yc+((q-pc)/ps)*ys*beta


def score(folder):
    import openpyxl
    root=folder/'external'
    a=np.load(root/'inputs.npz')
    receipt=json.loads((root/'seal.json').read_text())
    for k,v in receipt.items():
        if sha(root/k)!=v:raise ValueError('Third-lab seal mismatch')
    archive=np.load(root/'forecasts.npz')
    names=[k for k in archive.files if k not in ('weight_names','weight_values','direct_names','direct_values')]
    wb=openpyxl.load_workbook(folder/'source/frejno_proteins.xlsx',read_only=True,data_only=True)
    truth=np.full((len(a['xt']),len(a['target'])),np.nan)
    for panel in ('NCI60','CRC65'):
        ix=a['panel']==panel
        truth[ix]=observed(wb,panel,a['original'][ix],a['target'])
    wb.close()
    np.savez_compressed(root/'held.npz',original=a['original'],panels=a['panel'],targets=a['target'],y=truth)
    report={}
    for panel in ('NCI60','CRC65'):
        mask=a['panel']==panel;cal=mask&a['cal'];held=mask&~a['cal'];yy=truth[mask]; tissue=a['tt'][mask]
        retained=np.isfinite(yy).sum(0)>=5
        use=np.isfinite(truth[cal]).sum(0)>=4
        sd=np.maximum(np.nanstd(truth[cal][:,use],axis=0),.1)
        yheld=truth[held][:,use];ycal=truth[cal][:,use]
        calibrated={};rank={};pair={}
        for name in names:
            prediction=archive[name].astype(float)
            rank[name]=concordance(prediction[mask][:,retained],yy[:,retained])
            pair[name]=concordance(prediction[mask][:,retained],yy[:,retained],tissue)
            calibrated[name]=calibrate(prediction[cal][:,use],ycal,prediction[held][:,use])
        old='previous_specialist'; can='transfer_stack'
        calibrated['local_median']=np.broadcast_to(np.nanmedian(ycal,axis=0),yheld.shape)
        calibrated['local_mean']=np.broadcast_to(np.nanmean(ycal,axis=0),yheld.shape)
        x,q=normalized_pilots(a['xt'][cal],a['xt'][held],False)
        avg=np.nanmean(ycal,axis=0)
        residual=np.nan_to_num(ycal-avg)/np.maximum(.3,np.isfinite(ycal).mean(axis=0))
        for penalty in (1,5,20):
            k=x@x.T/x.shape[1];between=q@x.T/x.shape[1]
            calibrated[f'local_ridge_{penalty}']=avg+between@linalg.solve(k+penalty*np.eye(len(k)),residual,assume_a='pos')
        allnames=list(calibrated);loss=np.array([np.nanmean(abs(v-yheld)/sd,axis=1) for v in calibrated.values()])
        av=loss.mean(axis=1);idx=allnames.index(can)
        control=[i for i in range(len(allnames)) if i!=idx]
        strongest=min(control,key=lambda i:av[i]);score_ranges={}
        for k in (old,'augmented_direct_stack',allnames[strongest]):
            ci=allnames.index(k)
            score_ranges[k]=dict(difference=float(av[ci]-av[idx]),interval95=bootstrap(loss,a['donor'][held],idx,[ci]))
        report[panel]=dict(eligible=int(mask.sum()),calibration=int(cal.sum()),test=int(held.sum()),
                 rank_targets=int(retained.sum()),magnitude_targets=int(use.sum()),matched_values=int(np.isfinite(yheld).sum()),
                 source_rank=rank,within_tissue_rank=pair,
                 transfer_spearman=median_corr(archive[can][mask][:,retained],yy[:,retained]),
                 strongest_rank=max(rank,key=rank.get),standardized_mae=dict(zip(allnames,av.tolist())),
                 strongest=allnames[strongest],comparisons=score_ranges,
                 interval_strongest=bootstrap(loss,a['donor'][held],idx,control))
        np.savez_compressed(root/(panel+'_calibrated.npz'),original=a['original'][held],targets=a['target'][use],
                            truth=yheld,scale=sd,**calibrated)
    rec=dict(historical=len(a['x']),additional=len(a['ay']),panels=report)
    (root/'scores.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print([(p,d['eligible'],d['standardized_mae']['transfer_stack'],d['strongest'],d['source_rank']['transfer_stack']) for p,d in report.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','score','seal'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--old',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':prepare(args.folder,args.old)
    elif args.stage=='seal':
        d=args.folder/'external'
        (d/'seal.json').write_text(json.dumps({k:sha(d/k) for k in ('inputs.npz','forecasts.npz','cohort.tsv')},indent=2)+'\n')
    else:score(args.folder)
