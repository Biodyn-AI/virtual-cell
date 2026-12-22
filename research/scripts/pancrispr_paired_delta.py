"""Test static library offsets and tissue-stratified patient attribution for technical differences."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_matched_library import matched_delta
from pancrispr_paired_library_census import STUDY


def association(actual,pred,tissues,static,standardized):
    groups=[np.flatnonzero(tissues==s) for s in sorted(set(tissues)) if (tissues==s).sum()>1]
    tested=np.sort(np.concatenate(groups));n=len(tissues);scores=np.full((n,n),np.nan)
    for group in groups:
        for i in group:
            y=actual[i];eligible=np.isfinite(y);y=y[eligible]
            other=pred[group][:,eligible]
            if standardized:
                y=y-static[eligible];other=other-static[eligible];y=(y-y.mean())/max(y.std(),1e-8)
                other=(other-other.mean(1,keepdims=True))/np.maximum(other.std(1,keepdims=True),1e-8)
            scores[i,group]=np.abs(other-y).mean(1)
    gain=[]
    for g in groups:
        m=scores[np.ix_(g,g)];gain.extend((m.sum(1)-np.diag(m))/(len(g)-1)-np.diag(m))
    observed=float(scores[tested,tested].mean());random=np.zeros(9999);rng=np.random.default_rng(411660)
    for g in groups:
        assignments=g[np.argsort(rng.random((len(random),len(g))),axis=1)];random+=scores[g[None,:],assignments].sum(1)/len(tested)
    gain=np.array(gain);draws=rng.integers(0,len(gain),(10000,len(gain)))
    return dict(patients=len(tested),strata=len(groups),correct_error=observed,wrong_minus_correct=float(gain.mean()),
                ci95_conditional_on_roster=np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),one_sided_p=float((1+(random<=observed+1e-12).sum())/10000))


def run(root):
    d=root/'analyses'/STUDY;w=d/'clean_refit';o=json.loads((d/'scores.json').read_text());lock=json.loads((w/'paired_forecast_seal.json').read_text());
    if digest(d/'held.npz')!=o['held_sha256'] or digest(w/'admitted_train.npz')!=lock['inputs']['admitted_train.npz'] or digest(w/'paired_forecasts.npz')!=o['forecast_sha256']:raise ValueError('Frozen data changed')
    with np.load(d/'held.npz') as z,np.load(w/'paired_forecasts.npz') as b,np.load(w/'admitted_train.npz') as u:
        patients=np.array(o['patients']);rows=pd.read_csv(d/'roster.csv').set_index('ScreenID').loc[z['ids']];minfo=rows.drop_duplicates('PatientID').set_index('PatientID').loc[patients]
        iy=np.array([[np.flatnonzero((rows.PatientID==p)&(rows.Library==lib)).item() for p in patients] for lib in ('Avana','Humagne-CD')]);y=z['observed'][iy[0]]-z['observed'][iy[1]]
        use=axis_map(b['genes'],z['genes']);np.testing.assert_array_equal(b['ids'],z['ids']);methods=b['methods'].tolist();cube=b['forecasts'];est=[cube[i,iy[0]][:,use]-cube[i,iy[1]][:,use] for i in range(len(methods))]
        route=cube[methods.index('project__both_shifts'),iy[0]][:,use]-cube[methods.index('control_fitted'),iy[1]][:,use];methods.append('routed');est.append(route)
        cols=axis_map(u['genes'],z['genes'])+len(u['pilot']);target=u['cvalues'][:,cols];past=u['cold'][:,cols];libs=u['clibs'];drift=[];center=[]
        for lib in ('Avana','Humagne-CD'):
            ix=libs==lib;drift.append(matched_delta(past[ix],target[ix])[0]);center.append(np.nanmedian(target[ix],axis=0))
        shift=drift[0]-drift[1]
        for n,v in [('static_per_gene_current',center[0]-center[1]),('static_paired_release_shift',shift),('static_half_paired_release_shift',.5*shift),('static_zero',np.zeros(len(shift)))]:
            if not np.isfinite(v).all():raise ValueError('Incomplete training control')
            methods.append(n);est.append(np.broadcast_to(v,y.shape))
    limits=np.stack([np.nanmean(np.abs(e-y),axis=1) for e in est]);mean=limits.mean(1);static=[i for i,n in enumerate(methods) if n.startswith('static_')];best=static[int(np.argmin(mean[static]))]
    draws=np.random.default_rng(411662).multinomial(len(patients),np.ones(len(patients))/len(patients),size=10000)/len(patients)
    bs=limits@draws.T;vs={}
    for n in ['routed','control_fitted','project__both_shifts',methods[np.argmin(mean)]]:
        i=methods.index(n);vs[n]=dict(mae=float(mean[i]),rank=1+int((mean<mean[i]-1e-12).sum()),donor_wins_vs_best_static=int((limits[i]<limits[best]).sum()),
                                 gain_vs_reselected_static=float(mean[best]-mean[i]),ci95=np.quantile(bs[static].min(0)-bs[i],[.025,.975]).tolist())
    dynamic=[i for i,n in enumerate(methods) if n!='routed' and not n.startswith('static_')]
    ri=methods.index('routed');challenger=dynamic[int(np.argmin(mean[dynamic]))]
    vs['routed']['strongest_uniform_dynamic']=methods[challenger]
    vs['routed']['gain_vs_uniform_dynamic']=float(mean[challenger]-mean[ri])
    vs['routed']['ci95_vs_reselected_uniform_dynamic']=np.quantile(bs[dynamic].min(0)-bs[ri],[.025,.975]).tolist()
    attribution={}
    for n in ['routed','control_fitted','project__both_shifts']:
        attribution[n]={label:association(y,est[methods.index(n)],minfo.OncotreeLineage.to_numpy(),shift,scale) for label,scale in [('magnitude',False),('residual_shape',True)]}
    out=dict(genes=y.shape[1],patients=patients.tolist(),best_static=methods[best],ranked={methods[i]:float(mean[i]) for i in np.argsort(mean)},comparisons=vs,
             per_patient_delta_mae={n:l.tolist() for n,l in zip(methods,limits)},attribution=attribution,held_sha256=o['held_sha256'],forecast_sha256=o['forecast_sha256'])
    (d/'delta_attribution.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(vs,attribution)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    with threadpool_limits(3):run(parser.parse_args().root)
