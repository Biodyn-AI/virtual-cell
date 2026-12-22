"""Score paired identical-cell screens released after all historical refits were frozen."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest,rankdata
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_paired_library_census import STUDY
from pancrispr_paired_library_data import write


def interaction(loss,learned,fixed):
    gap=loss[learned]-loss[fixed]
    return gap,gap[0]-gap[1]


def signs(values):
    n=len(values);threshold=abs(np.mean(values))-1e-14
    if n<=15:
        samples=np.array(list(product((-1,1),repeat=n)),dtype='f4')
        p=float(np.mean(np.abs(samples@values/n)>=threshold));count=len(samples);exact=True
    else:
        rng=np.random.default_rng(411223);exceed=0;count=99999;exact=False
        for offset in range(0,count,1000):
            mat=2*rng.integers(0,2,(min(1000,count-offset),n))-1
            exceed+=int((np.abs(mat@values/n)>=threshold).sum())
        p=(1+exceed)/(1+count)
    wins=int((values>0).sum());nonzero=int((values!=0).sum())
    return dict(two_sided=p,draws=count,exact=exact,positive=wins,negative=nonzero-wins,ties=n-nonzero,
                exact_binomial=float(binomtest(wins,nonzero).pvalue) if nonzero else 1.)


def rank_losses(p,y):
    ry=rankdata(y);ry-=ry.mean();rp=rankdata(p,axis=1);rp-=rp.mean(1,keepdims=True)
    denom=np.linalg.norm(rp,axis=1)*np.linalg.norm(ry)
    if np.any(denom<=0): raise ValueError('Undefined rank correlation')
    return 1.-np.sum(ry[None,:]*rp,axis=1)/denom


def score(root):
    path=root/'analyses'/STUDY;h=path/'held.npz';fp=path/'clean_refit/paired_forecasts.npz';joint=path/'joint_seal.json'
    held=json.loads((path/'held_receipt.json').read_text());lock=json.loads(joint.read_text())
    if digest(h)!=held['sha256'] or digest(joint)!=held['joint_sha256'] or digest(fp)!=lock['forecast_sha256']:raise ValueError('Publication integrity check failed')
    roster=pd.read_csv(path/'roster.csv').set_index('ScreenID')
    if digest(path/'roster.csv')!=lock['roster_sha256']:raise ValueError('Roster changed')
    with np.load(h) as z,np.load(fp) as b:
        ids=z['ids'];genes=z['genes'];y=z['observed'];pos=axis_map(b['genes'],genes)
        np.testing.assert_array_equal(genes,lock['genes']);np.testing.assert_array_equal(b['ids'],ids)
        bank=b['forecasts'][:,:,pos];methods=b['methods'].tolist();strict=b['eligible_local90'][pos] if 'eligible_local90' in b else None
    rows=roster.loc[ids];patients=sorted(set(rows.PatientID));libs=['Avana','Humagne-CD']
    if len(patients)!=27 or len(ids)!=54:raise ValueError('Paired roster size changed')
    ix=np.array([[np.flatnonzero((rows.PatientID==pt)&(rows.Library==lib)).item() for pt in patients] for lib in libs]);new=rows.outside_previous_cohorts.to_numpy()[ix[0]]
    learned=methods.index('control_fitted');fixed=methods.index('project__both_shifts')
    nb=len(methods);loss=np.empty((nb,2,len(patients)));rank=np.empty_like(loss);centered=np.empty_like(loss);tighter=np.empty_like(loss)
    matched=[];agreement=[]
    wrong=['wrong_library__control_fitted','wrong_library__project_both_shifts']
    if not set(wrong)<=set(methods):raise ValueError('Missing frozen library-label controls')
    delta_losses={k:[] for k in ['control_fitted','project__both_shifts',*wrong,'zero_difference']}
    for i,patient in enumerate(patients):
        keep=np.isfinite(y[ix[:,i]]).all(0)
        if keep.sum()<100:raise ValueError('Insufficient paired measurements')
        matched.append(int(keep.sum()));y0=y[ix[0,i],keep];y1=y[ix[1,i],keep]
        agreement.append(dict(mae=float(np.mean(np.abs(y0-y1))),spearman=float(1-rank_losses(y0[None,:],y1)[0]),
                              shift_Avana_minus_Humagne=float(np.mean(y0-y1))))
        for key in delta_losses:
            predicted=0 if key=='zero_difference' else bank[methods.index(key),ix[0,i],keep]-bank[methods.index(key),ix[1,i],keep]
            delta_losses[key].append(float(np.mean(np.abs(predicted-(y0-y1)))))
        for j in range(2):
            row=ix[j,i];actual=y[row,keep];p=bank[:,row][:,keep].astype(float)
            if not np.isfinite(p).all():raise ValueError('Incomplete prediction')
            loss[:,j,i]=np.mean(np.abs(p-actual),axis=1)
            centered[:,j,i]=np.mean(np.abs((p-np.median(p,axis=1,keepdims=True))-(actual-np.median(actual))),axis=1)
            rank[:,j,i]=rank_losses(p,actual)
            if strict is not None:tighter[:,j,i]=np.abs(p[:,strict[keep]]-actual[strict[keep]]).mean(1)
    stats={}
    for label,metric in [('mae',loss),('within_screen_rank_loss',rank),('median_centered_mae',centered),*([('local90_mae',tighter)] if strict is not None else [])]:
        stats[label]={}
        for subgroup,use in [('all',np.ones(len(new),bool)),('previously_outside',new),('previous_controls',~new)]:
            subset=metric[:,:,use];gap,overall=interaction(subset,learned,fixed);n=len(overall)
            draws=np.random.default_rng(411222).integers(0,n,(10000,n))
            def uncertainty(vec):return dict(mean=float(vec.mean()),ci95=np.quantile(vec[draws].mean(1),[.025,.975]).tolist())
            local={}
            for i,lib in enumerate(libs):
                means=subset[:,i].mean(1);order=np.argsort(means)
                local[lib]=dict(learned=uncertainty(subset[learned,i]),fixed=uncertainty(subset[fixed,i]),learned_minus_fixed=uncertainty(gap[i]),
                                best=methods[order[0]],best_loss=float(means[order[0]]),ranked={methods[k]:float(means[k]) for k in order})
            routed=(subset[fixed,0]+subset[learned,1])/2
            alternatives={'fixed_both':subset[fixed].mean(0),'learned_both':subset[learned].mean(0),'inverse_route':(subset[learned,0]+subset[fixed,1])/2}
            other=subset.mean(1);reselected=(other[:,draws].mean(2)).min(0)-routed[draws].mean(1)
            stats[label][subgroup]=dict(patients=n,interaction=uncertainty(overall),random_sign=signs(overall),libraries=local,individual_interactions=overall.tolist(),
                 route=uncertainty(routed),route_gain={k:uncertainty(v-routed) for k,v in alternatives.items()},
                 strongest_single_method=methods[np.argmin(other.mean(1))],route_vs_reselected_ci95=np.quantile(reselected,[.025,.975]).tolist())
    negative={}
    for subgroup,use in [('all',np.ones(len(new),bool)),('previously_outside',new),('previous_controls',~new)]:
        draws=np.random.default_rng(411225).integers(0,use.sum(),(10000,use.sum()))
        values={k:np.asarray(v)[use] for k,v in delta_losses.items()}
        local={}
        for proper,opposite in zip(['control_fitted','project__both_shifts'],wrong):
            correct=methods.index(proper);incorrect=methods.index(opposite)
            delta=values[opposite]-values[proper]
            screen_gain=loss[incorrect][:,use].mean(0)-loss[correct][:,use].mean(0)
            local[proper]=dict(correct_label_difference_mae=float(values[proper].mean()),wrong_label_difference_mae=float(values[opposite].mean()),
                 zero_difference_mae=float(values['zero_difference'].mean()),delta_mae_gain=float(delta.mean()),delta_gain_ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                 screen_mae_gain=float(screen_gain.mean()),screen_gain_ci95=np.quantile(screen_gain[draws].mean(1),[.025,.975]).tolist())
        negative[subgroup]=local
    result=dict(library_label_control=negative,donor_delta_mae=delta_losses,patients=patients,outside_previous_cohorts=new.tolist(),genes=len(genes),matched_counts=matched,methods=methods,libraries=libs,
                experiments=agreement,per_patient_mae=loss.tolist(),analyses=stats,held_sha256=held['sha256'],forecast_sha256=lock['forecast_sha256'],joint_seal_sha256=digest(joint))
    write(path/'scores.json',result)
    for s,record in stats['mae'].items():print(s,record['interaction'],record['random_sign'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);score(p.parse_args().root)
