"""Translate frozen electrical and calcium simulations to the three sites' duration endpoints."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

from human_coupling_v3 import TRAIN, digest

LIMITS={'Ncardia':5.,'Janssen':4.,'MSD':10.}
CLASSES=('NE','Prolong','Short')


def normalize(name):
    name=name.lower().strip().replace(' ','').replace(',','').replace('-','')
    return 'sotalol' if name.endswith('sotalol') else name


def strongest(values):
    return float(values[int(np.argmax(np.abs(values)))])


def classify(value,limit):
    return 'Prolong' if value>limit else 'Short' if value < -limit else 'NE'


def measured(article,part):
    tags=BeautifulSoup(article.read_bytes(),'html.parser').select('#kfz102-T3 tbody tr');out={}
    for tag in tags:
        cells=tag.find_all('td',recursive=False)
        if len(cells)==10:cells=cells[1:]
        if len(cells)!=9:raise ValueError('Unexpected publication table layout')
        drug=normalize(cells[0].get_text(' ',strip=True))
        if (part=='train' and drug not in TRAIN) or (part=='held' and drug in TRAIN) or drug=='azimilide':continue
        labels=[e.get_text(' ',strip=True) for e in cells[3:6]]
        if not set(labels)<=set(CLASSES)|{'A'}:raise ValueError('Unexpected duration classification: '+str(labels))
        if drug in out:raise ValueError('Duplicate drug row')
        out[drug]=dict(zip(LIMITS,labels))
    return out


def freeze(native_path,article,out):
    if out.exists():raise ValueError('Frozen calcium forecasts exist')
    n=json.loads(native_path.read_text());native=pd.DataFrame(n['rows']);all_drugs=sorted(set(native.drug)-{'azimilide'});train=measured(article,'train')
    if set(train)!=TRAIN:raise ValueError('Mismatch in development roster')
    majority={site:pd.Series([labels[site] for labels in train.values() if labels[site]!='A']).mode()[0] for site in LIMITS}
    multipliers={};rows=[]
    for drug in all_drugs:
        p={};sub=native[native.drug.eq(drug)].sort_values('dose');z=sub[sub['mode'].eq('full')]
        for mode,group in sub.groupby('mode'):
            valid=group.capture & group.repolarized
            for key,source in (('calcium','cad90_ms'),('electrical','apd90_ms')):
                base=n['vehicle'][source];change=100*(group[source].where(valid,base).fillna(base)/base-1)
                p[f'{key}_{mode}']=strongest(change.to_numpy())
        b=np.stack(z.blocks);p['signed_balance']=strongest(100*(b[:,0]-b[:,1]-b[:,2]));p['herg_occupancy']=strongest(100*b[:,0]);p['unchanged']=0.
        multipliers[drug]=p
        for site,limit in LIMITS.items():
            row={k:classify(v,limit) for k,v in p.items()};row['development_majority']=majority[site];rows.append(dict(drug=drug,site=site,**row))
    out.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),native_sha256=digest(native_path),
                    article_sha256=digest(article),excluded_preview=['azimilide'],limits=LIMITS,development_majorities=majority,
                    source_scales=multipliers,forecasts=rows),indent=2,allow_nan=False)+'\n')


def evaluate(raw,observations):
    frame=pd.DataFrame(raw['forecasts']).set_index(['drug','site']);drugs=sorted(observations);sites=list(LIMITS);methods=frame.columns.tolist()
    known=np.array([[observations[d][s] for s in sites] for d in drugs]);pred=np.stack([frame.loc[(d,s)].to_numpy() for d in drugs for s in sites]).reshape(len(drugs),len(sites),-1)
    W=np.random.default_rng(20261205).multinomial(len(drugs),np.ones(len(drugs))/len(drugs),size=10000);weights=np.vstack([np.ones(len(drugs)),W]);recalls=[];by_site={}
    for j,s in enumerate(sites):
        part=[]
        for label in CLASSES:
            positive=known[:,j]==label;total=weights@positive
            if not positive.any():continue
            numerator=weights@((pred[:,j,:]==label)&positive[:,None]);part.append(np.divide(numerator,total[:,None],out=np.full(numerator.shape,np.nan),where=total[:,None]>0))
        score=np.nanmean(np.stack(part),axis=0);by_site[s]=dict(valid_drugs=int((known[:,j]!='A').sum()),class_counts={c:int((known[:,j]==c).sum()) for c in CLASSES},
                                                   balanced_accuracy=dict(zip(methods,score[0].tolist())))
        recalls.append(score)
    combined=np.nanmean(recalls,axis=0);mask=known!='A';rawacc=(pred==known[:,:,None])[mask].mean(0);ours=methods.index('calcium_full');results={}
    for i,k in enumerate(methods):
        d=combined[1:,ours]-combined[1:,i];results[k]=dict(balanced_accuracy=float(combined[0,i]),accuracy=float(rawacc[i]),
                                                         difference_for_full=float(combined[0,ours]-combined[0,i]),gain95=np.quantile(d,[.025,.975]).tolist())
    return dict(drug_count=len(drugs),available=int(mask.sum()),sites=by_site,methods=results,unavailable=[(d,s) for d in drugs for s in sites if observations[d][s]=='A'])


def score(native,article,frozen,out):
    raw=json.loads(frozen.read_text());
    if digest(native)!=raw['native_sha256'] or digest(article)!=raw['article_sha256']:raise ValueError('Source changed')
    held=measured(article,'held');train=measured(article,'train');assert len(held)==15 and len(train)==12 and not set(held)&set(train)
    report=dict(forecast_sha256=digest(frozen),held=evaluate(raw,held),all_excluding_preview=evaluate(raw,{**train,**held}),observations=held)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({k:round(v['balanced_accuracy'],3) for k,v in report['held']['methods'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['freeze','score'])
    for key in ('native','article','frozen'):p.add_argument(key,type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args()
    if a.stage=='freeze':freeze(a.native,a.article,a.frozen)
    else:score(a.native,a.article,a.frozen,a.out)
