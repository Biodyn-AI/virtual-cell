"""Audit the experimental means and drug-clustered uncertainty separately from the scoring code."""
import argparse
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
import pandas as pd
from scipy.stats import spearmanr

from human_coupling_v3 import TRAIN, digest, drug_key


def weighted_rank_corr(y,x,weights):
    # Each bootstrap multiplicity repeats an entire drug. Compute exact midranks under
    # those multiplicities instead of treating its four concentrations as independent.
    x,y=np.asarray(x),np.asarray(y);w=np.asarray(weights,float)
    def centered(v):
        pairs=(v[:,None]<v[None,:])+.5*(v[:,None]==v[None,:]);rank=w@pairs
        return rank-(w*rank).sum(1)[:,None]/w.sum(1)[:,None]
    a,b=centered(x),centered(y);den=np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
    return np.divide((w*a*b).sum(1),den,out=np.full(len(w),np.nan),where=den>0)


def rank_table(frame,observed,drugs,chosen):
    labels=np.array(drugs);unique,ix=np.unique(labels,return_inverse=True);n=len(unique)
    weights=np.random.default_rng(20261205).multinomial(n,np.ones(n)/n,size=10000)[:,ix]
    weights=np.vstack([np.ones(len(ix)),weights]);rows={};scores={}
    for k in frame:
        est=np.asarray(frame[k]);
        if not np.isfinite(est).all():raise ValueError('Method needs complete comparison support')
        if len(set(est))==1:continue
        scores[k]=weighted_rank_corr(observed,est,weights)
        np.testing.assert_allclose(scores[k][0],spearmanr(observed,est).statistic,atol=2e-15)
    for k,values in scores.items():
        gain=scores[chosen]-values
        rows[k]=dict(rho=float(values[0]),rho95=np.nanquantile(values[1:],[.025,.975]).tolist(),gain=float(gain[0]),
                     paired_gain95=np.nanquantile(gain[1:],[.025,.975]).tolist())
    return rows


def audit(source,a,out):
    w=load_workbook(source/'Blinova_etal_2018_data.xlsx',read_only=True,data_only=True);s=w.active;stream=s.values;names=next(stream);positions={name:names.index(name) for name in ('Drug_Name','conc','site','Cell_type','ddFPDc')};d={}
    for row in stream:
        drug=drug_key(row[positions['Drug_Name']]);site=row[positions['site']];v=row[positions['ddFPDc']]
        if drug not in TRAIN and int(site)%2==0 and isinstance(v,(float,int)) and np.isfinite(v):
            key=drug,int(row[positions['conc']]),int(site),row[positions['Cell_type']];d.setdefault(key,[]).append(v)
    w.close();by_site={}
    for (drug,dose,site,_),values in d.items():by_site.setdefault((drug,dose,site),[]).append(np.mean(values))
    by_dose={}
    for (drug,dose,_),values in by_site.items():by_dose.setdefault((drug,dose),[]).append(np.mean(values))
    obs=pd.Series({k:np.mean(v) for k,v in by_dose.items()}).sort_index();obs.index.names=['drug','dose']
    report=json.loads((a/'held_scores.json').read_text());frozen=json.loads((a/'comparison_forecasts.json').read_text());f=pd.DataFrame(frozen['predictions']).set_index(['drug','dose']).loc[obs.index];
    reported=pd.DataFrame(report['primary']['observed']).set_index(['drug','dose']).value.loc[obs.index]
    np.testing.assert_allclose(obs,reported,rtol=0,atol=1e-10)
    errors=f.sub(obs,axis=0).abs().groupby(level='drug').mean();direct=errors.mean()
    error=max(abs(report['primary']['methods'][k]['mae_ms']-v) for k,v in direct.items());assert error<1e-10
    idx=np.random.default_rng(20261205).integers(len(errors),size=(10000,len(errors)));contrasts={}
    for k in errors:
        diff=(errors[k]-errors.native_full).to_numpy();contrasts[k]=dict(gain=float(np.mean(diff)),gain95=np.quantile(diff[idx].mean(1),[.025,.975]).tolist(),winning_drugs=int((diff>0).sum()))
    result=dict(source_sha256=digest(source/'Blinova_etal_2018_data.xlsx'),methods=len(f.columns),numeric_rows=sum(map(len,d.values())),
                conditions=len(obs),max_mean_error=float(abs(obs-reported).max()),max_mae_error=float(error),
                native_mae_comparisons=contrasts,rank=rank_table(f,obs,obs.index.get_level_values('drug'),'native_full'))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','analysis','out'):p.add_argument(k,type=Path)
    a=p.parse_args();audit(a.source,a.analysis,a.out)
