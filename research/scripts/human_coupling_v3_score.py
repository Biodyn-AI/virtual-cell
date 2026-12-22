"""Calibrate only against prespecified development records, then score sealed cardiac forecasts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from human_coupling_v3 import CHANNELS, TRAIN, digest, drug_key

PENALTIES=(.001,.01,.1,1.,10.,100.)
NAMESPACE='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
MODEL='channel_ridge_plus_native'


def observed(path,development):
    """Decode the outcome cell only after checking the row's drug and lab partition."""
    records=[]
    with zipfile.ZipFile(path) as book:
        strings=[''.join(t.text or '' for t in entry.iter(NAMESPACE+'t')) for entry in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        def read(cell):
            if cell is None:return ''
            t=cell.findtext(NAMESPACE+'v')
            if t is None:return ''
            return strings[int(t)] if cell.get('t')=='s' else t
        with book.open('xl/worksheets/sheet1.xml') as sheet:
            for _,row in ET.iterparse(sheet,events=('end',)):
                if row.tag!=NAMESPACE+'row':continue
                cols={c.get('r').rstrip('0123456789'):c for c in row.findall(NAMESPACE+'c')}
                if row.get('r')=='1':
                    if [read(cols[c]) for c in 'ABDFHI']!=['Drug_Name','Cell_type','Platform','conc','ddFPDc','site']:
                        raise ValueError('Experimental workbook headers changed')
                else:
                    drug=drug_key(read(cols.get('A')));raw_site=read(cols.get('I'))
                    if raw_site:
                        site=int(raw_site)
                        included=drug in TRAIN and site%2==1 if development else drug not in TRAIN and site%2==0
                        if included:
                            records.append((drug,int(read(cols['F'])),site,read(cols['B']),read(cols['D']),read(cols.get('H'))))
                row.clear()
    df=pd.DataFrame(records,columns=['drug','dose','site','cell','platform','raw']);df['value']=pd.to_numeric(df.raw,errors='coerce')
    if np.isinf(df.value).any():raise ValueError('Nonfinite numerical experimental value')
    return df


def collapse_sites(frame):
    # Average replicates before lines and then sites. Replicate-rich labs get equal weight.
    means=frame.groupby(['drug','dose','site','cell']).value.mean().dropna()
    means=means.groupby(level=['drug','dose','site']).mean()
    return means.groupby(level=['drug','dose']).mean()


def features(native):
    base=native['vehicle']['apd90_ms'];df=pd.DataFrame(native['rows'])
    core=df[df['mode']=='full'].set_index(['drug','dose']).sort_index()
    block=np.stack(core.blocks);m=pd.DataFrame(block,index=core.index,columns=CHANNELS)
    for mode in ('full','herg_only','no_calcium'):
        row=df[df['mode']==mode].set_index(['drug','dose']).reindex(core.index)
        # The registered recovery prediction on failed captures is the unperturbed duration.
        m['native_'+mode]=row.apd90_ms.fillna(base)-base
    return m,base


def matrix(frame,mode,base):
    if mode=='hERG_ridge':return frame[['hERG']].to_numpy()
    if mode=='signed_balance':return (frame.hERG-frame.CaL-frame.Late_sodium).to_numpy()[:,None]
    if mode=='native_calibrated':return frame[['native_full']].to_numpy()/base
    x=frame[list(CHANNELS)].to_numpy()
    if mode==MODEL:x=np.column_stack([x,frame.native_full/base])
    return x


def estimate(x,y,z,penalty,gamma):
    y=np.asarray(y)
    if gamma is None:
        return z@np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y)
    def kernel(a,b):
        return np.exp(-gamma*cdist(a,b,'sqeuclidean'))-np.exp(-gamma*(a*a).sum(1))[:,None]-np.exp(-gamma*(b*b).sum(1))[None,:]+1.
    return kernel(z,x)@np.linalg.solve(kernel(x,x)+penalty*np.eye(len(x)),y)


def fit_model(frame,base,obs,mode):
    train=frame.loc[obs.index];x=matrix(train,mode,base);z=matrix(frame,mode,base);y=obs.to_numpy();drugs=train.index.get_level_values('drug').to_numpy()
    grid=[(p,g) for p in PENALTIES for g in ((.25,1.,4.) if mode=='all_channel_kernel' else (None,))]
    trials=[]
    for p,g in grid:
        errors=[]
        for drug in sorted(set(drugs)):
            held=drugs==drug
            yp=estimate(x[~held],y[~held],x[held],p,g)
            errors.append(abs(yp-y[held]).mean())
        trials.append(float(np.mean(errors)))
    i=int(np.argmin(trials));p,g=grid[i];pred=estimate(x,y,z,p,g)
    return pred,dict(penalty=p,gamma=g,development_drug_cv_mae=trials[i])


def calibrate(native_file,workbook,path):
    if path.exists():raise ValueError('Numerical forecasts already frozen')
    native=json.loads(native_file.read_text());f,base=features(native);obs=collapse_sites(observed(workbook,True))
    if set(obs.index.get_level_values('drug'))!=TRAIN:raise ValueError('Unexpected development drugs')
    pred={'vehicle':np.zeros(len(f))};fit={}
    for mode in ('full','herg_only','no_calcium'):pred['native_'+mode]=f['native_'+mode].to_numpy()
    for mode in (MODEL,'all_channel_ridge','all_channel_kernel','hERG_ridge','signed_balance','native_calibrated'):
        pred[mode],fit[mode]=fit_model(f,base,obs,mode)
    for mode in ('vehicle','native_full','native_no_calcium','native_herg_only'):
        raw=pd.Series(pred[mode],index=f.index).reindex(obs.index)
        fit[mode]=dict(development_drug_cv_mae=float(abs(raw-obs).groupby(level='drug').mean().mean()))
    selected=min((k for k in fit if k!=MODEL),key=lambda k:fit[k]['development_drug_cv_mae'])
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),native_sha256=digest(native_file),workbook_sha256=digest(workbook),
                script_sha256=digest(__file__),develop_drugs=sorted(TRAIN),development_sites=[1,3,5,7,9],
                development_outcomes=obs.reset_index().to_dict('records'),fit=fit,training_selected_competitor=selected,
                predictions=pd.DataFrame(pred,index=f.index).reset_index().to_dict('records'))
    path.write_text(json.dumps(frozen,indent=2,allow_nan=False)+'\n')
    print('Sealed',len(f),'numerical conditions before held outcome access')


def score(native_file,workbook,frozen_file,out):
    raw=json.loads(frozen_file.read_text());native=json.loads(native_file.read_text());
    if raw['native_sha256']!=digest(native_file) or raw['workbook_sha256']!=digest(workbook):raise ValueError('Frozen inputs changed')
    held=observed(workbook,False);pred=pd.DataFrame(raw['predictions']).set_index(['drug','dose']);
    def evaluate(frame):
        obs=collapse_sites(frame);fit=pred.loc[obs.index];deviation=fit.sub(obs,axis=0).abs().groupby(level='drug').mean();n=len(deviation)
        sample=np.random.default_rng(20261205).integers(n,size=(10000,n));rows={}
        for method in fit:
            baseline=deviation[method];gain=baseline-deviation[MODEL];corr=spearmanr(obs,fit[method]).statistic if fit[method].nunique()>1 else None
            rows[method]=dict(mae_ms=float(baseline.mean()),spearman=float(corr) if corr is not None else None,
                              gain_for_joint_ms=float(gain.mean()),gain95=np.quantile(gain.to_numpy()[sample].mean(1),[.025,.975]).tolist(),
                              drugs_joint_wins=int((gain>0).sum()))
        native_pairs={}
        for mode in ('native_herg_only','native_no_calcium'):
            effect=deviation[mode]-deviation.native_full
            native_pairs[mode]=dict(gain_for_full=float(effect.mean()),gain95=np.quantile(effect.to_numpy()[sample].mean(1),[.025,.975]).tolist(),drugs_full_wins=int((effect>0).sum()))
        return dict(drug_count=n,conditions=len(obs),methods=rows,native_ablations=native_pairs,
                    observed=obs.reset_index().to_dict('records'),by_drug=deviation.to_dict('index'))
    counts=held.groupby(['drug','dose']).value.agg(['size','count']).reset_index()
    result=dict(forecast_sha256=digest(frozen_file),native_file_sha256=digest(native_file),sites=sorted(held.site.unique().tolist()),
                total_rows=len(held),numeric_rows=int(held.value.notna().sum()),missing_tokens=held.loc[held.value.isna(),'raw'].value_counts(dropna=False).to_dict(),
                coverage=counts.to_dict('records'),native_failures=pd.DataFrame(native['rows']).groupby('mode').apd90_ms.apply(lambda x:int(x.isna().sum())).to_dict(),
                training_selected_baseline=raw['training_selected_competitor'],primary=evaluate(held),
                subgroups={name:evaluate(part) for name,part in held.groupby('platform')},
                by_cell={name:evaluate(part) for name,part in held.groupby('cell')})
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print([(name,round(row['mae_ms'],3)) for name,row in result['primary']['methods'].items()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','score'))
    for n in ('native','workbook','frozen'):p.add_argument(n,type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args()
    if a.stage=='freeze':calibrate(a.native,a.workbook,a.frozen)
    else:score(a.native,a.workbook,a.frozen,a.out)
