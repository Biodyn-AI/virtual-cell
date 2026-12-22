"""Estimate drug-specific organoid sensitivity ranks from two measured pilot drugs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


PILOTS=['Gemcitabine','Paclitaxel']
TARGETS=['5-FU','Oxaliplatin','SN-38']
PENALTIES=(0.,.003,.01,.03,.1,.3,1.)


def percentiles(values):
    values=np.asarray(values,dtype=float)
    ranked=np.full(values.shape,np.nan)
    ok=np.isfinite(values)
    if np.any(ok):
        ranked[ok]=(rankdata(values[ok])-.5)/ok.sum()
    return ranked


def source_table(source):
    meta=pd.read_excel(source/'tiriac-s1.xlsx',sheet_name='Patient-Derived Organoid Cohort',header=1)
    screen=pd.read_excel(source/'tiriac-s4.xlsx',sheet_name='Chemo ',header=1,usecols=['Sample ID',*PILOTS,*TARGETS])
    meta=meta.loc[meta.Organoid.notna() & meta['Tumor'].eq('YES')].set_index('Organoid',verify_integrity=True)
    if not set(screen['Sample ID']).issubset(meta.index):
        raise ValueError('A development organoid cannot be assigned uniquely to a tumor patient')
    screen.index=meta.loc[screen['Sample ID'],'Patient number'].to_numpy()
    return screen[PILOTS+TARGETS].apply(pd.to_numeric,errors='coerce').groupby(level=0).mean().dropna(subset=PILOTS)


def forecast_bank(x,y,query,penalty):
    def design(p):
        return np.column_stack((p.mean(1)-.5,(p[:,0]-p[:,1])/2))
    a=design(x);b=design(query)
    ok=np.isfinite(y)
    column_means=np.nanmean(y,axis=0)
    # Pooled regression learns how a culture's general drug resistance carries
    # to other compounds. Drug-specific fits have the same two input readings.
    ave=np.broadcast_to(a[:,0,None],y.shape)
    shared_slope=np.sum(ave[ok]*(y-column_means)[ok])/max(np.sum(ave[ok]**2),1e-12)
    anchor=np.array([shared_slope,0.])
    shape=(len(query),y.shape[1])
    out={n:np.broadcast_to(v[:,None],shape) for n,v in [('constant',np.full(len(query),.5)),
         ('gemcitabine',query[:,0]),('paclitaxel',query[:,1]),('pilot_average',query.mean(1))]}
    out['shared_regression']=column_means+b@anchor[:,None]
    for name,p,prior in [('separate_linear',0.,np.zeros(2)),('separate_ridge',.03,np.zeros(2)),('pooled_drug_ridge',penalty,anchor)]:
        pred=np.empty(shape)
        for j in range(y.shape[1]):
            use=ok[:,j]; xx=a[use];yy=y[use,j]
            centered=xx-xx.mean(0)
            gram=centered.T@centered/len(xx)
            weights=np.linalg.solve(gram+(p+1e-10)*np.eye(2),centered.T@(yy-yy.mean())/len(xx)+p*prior)
            pred[:,j]=yy.mean()+(b-xx.mean(0))@weights
        out[name]=pred
    dist=((b[:,None]-a[None])**2).sum(2)
    for k in (3,10):
        pp=np.empty(shape)
        for j in range(y.shape[1]):
            use=ok[:,j]
            nearest=np.argsort(dist[:,use],axis=1,kind='stable')[:,:k]
            pp[:,j]=y[use,j][nearest].mean(1)
        out['neighbors_'+str(k)]=pp
    return {n:np.clip(v,0,1) for n,v in out.items()}


def load_pilots(source,folder,cohort):
    if cohort=='japan':
        return pd.read_csv(folder/'japan_pilots.csv').groupby('id')[PILOTS].mean()
    if cohort!='shanghai':
        raise ValueError('Unsupported study')
    meta=pd.read_excel(source/'41467_2022_29857_MOESM4_ESM.xlsx',header=1)
    valid=meta.loc[meta['Sample ID'].str.startswith('CAS-DAC') & meta['Number of Samples Per Patient'].eq(1),'Sample ID']
    # Select the two input rows before numerical conversion. The remaining drug
    # rows are omitted entirely from fitting and from the input table on disk.
    from openpyxl import load_workbook
    book=load_workbook(source/'41467_2022_29857_MOESM11_ESM.xlsx',read_only=True,data_only=True)
    rows=book.active.iter_rows(values_only=True)
    next(rows);names=next(rows)[1:]
    pilot={row[0]:row[1:] for row in rows if row[0] in ('GEM','PTX')}
    book.close()
    frame=pd.DataFrame({p:pilot[k] for p,k in zip(PILOTS,('GEM','PTX'))},index=names)
    return frame.loc[frame.index.isin(valid)].apply(pd.to_numeric,errors='raise').dropna()


def ranks(matrix):
    return np.column_stack([percentiles(v) for v in np.asarray(matrix).T])


def calibrate(table):
    ordered=sorted(table.index,key=lambda p:hashlib.sha256(('pdac-5-drugs:'+str(p)).encode()).hexdigest())
    fold={p:i%5 for i,p in enumerate(ordered)}
    scores=[]
    for penalty in PENALTIES:
        errs=[]
        for i in range(5):
            take=np.array([fold[p]==i for p in table.index])
            tr=table.loc[~take];te=table.loc[take]
            estimate=forecast_bank(ranks(tr[PILOTS]),ranks(tr[TARGETS]),ranks(te[PILOTS]),penalty)
            errs.append(np.nanmean(abs(estimate['pooled_drug_ridge']-ranks(te[TARGETS])),axis=0))
        scores.append(float(np.mean(errs)))
    return PENALTIES[int(np.argmin(scores))],scores


def freeze(source,folder):
    training=source_table(source)
    chosen,cv=calibrate(training)
    seal={'training_patients':len(training),'training_ids':list(map(str,training.index)),'source_finite_n':training.notna().sum().to_dict(),
          'penalties':PENALTIES,'source_cv':cv,'chosen':chosen,'cohorts':{}}
    for cohort in ('japan','shanghai'):
        inputs=load_pilots(source,folder,cohort)
        if inputs.index.has_duplicates or len(inputs)<5:raise ValueError('Ineligible recipient cohort')
        bank=forecast_bank(ranks(training[PILOTS]),ranks(training[TARGETS]),ranks(inputs),chosen)
        path=folder/(cohort+'_forecast.npz')
        np.savez_compressed(path,ids=inputs.index.to_numpy(dtype=str),targets=np.array(TARGETS),pilots=inputs.to_numpy(),
                            methods=np.array(list(bank)),forecasts=np.stack(list(bank.values())))
        seal['cohorts'][cohort]={'ids':inputs.index.tolist(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (folder/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','folder'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    freeze(args.source,args.folder)
