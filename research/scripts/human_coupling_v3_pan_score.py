"""Score the frozen independent laboratory forecasts at drug and concentration level."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from human_coupling_v3 import TRAIN, digest
from human_coupling_v3_audit import rank_table


def number(text):
    value=text.replace('−','-').replace('×','x').strip()
    if value in ('','-','—'):return np.nan
    if 'x10' in value:
        mantissa,exponent=value.split('x10')
        # Several published cells end in x10 with no exponent. They cannot select an unambiguous dose.
        return float(mantissa)*10.**int(exponent) if exponent else np.nan
    return float(value)


def reported(path):
    root=ET.parse(path);tab=next(root.iter('table-wrap'));records=[]
    for row in tab.findall('.//tbody/tr'):
        c=[''.join(t.itertext()).strip() for t in row.findall('td')];drug=c[1].lower()
        if drug=='clarithromycin':continue
        idx=int(c[6]);pct=number(c[7]);dose=number(c[2])*number(c[5]);records.append((drug,pct,dose,idx))
    return pd.DataFrame(records,columns=['drug','observed','reported_dose','code']).set_index('drug')


def compare(frame,ref='native_full'):
    frame=frame.loc[np.isfinite(frame.observed)];obs=frame.observed;methods=frame.drop(columns='observed');groups=np.asarray(frame.index.get_level_values('drug'));out={}
    for method in methods:
        valid=np.isfinite(methods[method]) & np.isfinite(methods[ref]);sub=methods.loc[valid];y=obs.loc[valid];drugs=groups[valid];n=len(np.unique(drugs))
        cols=[method,ref] if method!=ref else [ref]
        if method=='vehicle' or n<3:
            rho={}
        else:rho=rank_table(sub[cols],y,drugs,ref).get(method,{})
        errors=sub[cols].sub(y,axis=0).abs().groupby(drugs).mean();mae=float(errors[method].mean());delta=(errors[method]-errors[ref]).to_numpy();rng=np.random.default_rng(20261205).integers(n,size=(10000,n))
        out[method]=dict(n_drugs=n,conditions=len(y),mae_pct=mae,gain_mae_for_native=float(np.mean(delta)),mae_gain95=np.quantile(delta[rng].mean(1),[.025,.975]).tolist(),**rho)
    return out


def summaries(pred,measured):
    cols=pred.columns.drop(['drug','dose','micromolar']);summary={};at_dose={};join={}
    for drug,group in pred.groupby('drug'):
        if drug not in measured.index:continue
        r=measured.loc[drug];d={'observed':float(r.observed)}
        for k in cols:
            y=group[k].dropna().to_numpy();d[k]=float(y[np.argmax(abs(y))]) if len(y) else np.nan
        summary[drug]=d
        matches=group[abs(group.micromolar-r.reported_dose)<=.06*r.reported_dose] if r.reported_dose>0 else group.iloc[0:0]
        join[drug]=dict(reported_dose=(float(r.reported_dose) if np.isfinite(r.reported_dose) else None),matched_doses=matches.micromolar.tolist())
        if len(matches)==1:at_dose[drug]={'observed':r.observed,**matches.iloc[0][cols].to_dict()}
    frames=[pd.DataFrame(d).T.rename_axis('drug') for d in (summary,at_dose)]
    return frames,join


def score(a,source,out):
    raw=json.loads((a/'pan_frozen.json').read_text());forecasts=pd.DataFrame(raw['forecasts_pct']);pop=forecasts[~forecasts.drug.isin(TRAIN|{'clarithromycin','flecainide'})];assert pop.drug.nunique()==15
    prior=json.loads((a/'pan_prior_frozen.json').read_text());p=pd.DataFrame(prior['forecasts_pct']);earlier=pop.merge(p,on=['drug','dose','micromolar'],validate='one_to_one');obs=reported(source/'PMC9780517.xml');data={}
    for panel,df in [('held',pop),('all',forecasts),('prior',earlier)]:
        (summary,at),joins=summaries(df,obs)
        data[panel]=dict(summary=compare(summary),selected_dose=compare(at),dose_alignment=joins)
    result=dict(pan_sha256=digest(a/'pan_frozen.json'),prior_sha256=digest(a/'pan_prior_frozen.json'),article_sha256=digest(source/'PMC9780517.xml'),**data)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k in ('summary','selected_dose'):
        print(k,sorted([(name,round(row.get('rho') or 0,3)) for name,row in result['held'][k].items()],key=lambda v:-v[1])[:6])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('analysis','source','out'):p.add_argument(key,type=Path)
    a=p.parse_args();score(a.analysis,a.source,a.out)
