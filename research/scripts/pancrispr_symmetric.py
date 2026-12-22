"""Fit equal-budget historical-control calibration to alternative L200 source models."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from pancrispr_control_fit import control_folds,fit_weights,honest_historical,local_components,assemble_components
from pancrispr_goloco import run as authored
from pancrispr_independent import official_matrix
from pancrispr_independent_refit import hash_file
from pancrispr_landmark import component_forecasts
from pancrispr_landmark_score import output_fit,calibrations
from organoid_trplet_score import axis_map

P='2026-12-05-pancrispr-landmark'
S='2026-12-05-pancrispr-second'
A='2026-12-05-pancrispr-symmetric'


def data_paths(root):
    return root/'analyses'/P,root/'analyses'/A,root/'verification'/'2026-12-05-pancrispr-independent'


def query(root):
    p,a,validation=data_paths(root);a.mkdir(exist_ok=True)
    if (a/'control_query.npz').exists():raise FileExistsError('Query already built')
    rows=list(csv.DictReader((p/'paired_controls_roster.csv').open()));libs=np.array([r['Library'] for r in rows]);patients=np.array([r['PatientID'] for r in rows]);ids=np.array([r['ScreenID'] for r in rows])
    with np.load(validation/'refit_author_query.npz') as r,np.load(p/'history.npz') as h,np.load(p/'project_all.npz') as j:
        genes=r['genes'];pilot=h['pilot'];historic=h['patients'];keep=~np.isin(historic,patients);train=r['train'];y=r['y'];features=r['features'];trees=r['tree_counts'];bins=j['bins']
        old=np.column_stack([h['train_pilot'],y]);default=np.nanmedian(old[keep],axis=0);historical_rows=old[axis_map(historic,patients)]
    folds,votes=control_folds(patients);allgenes=np.r_[pilot,genes];cut=len(pilot)
    current=np.empty((len(ids),len(allgenes)),dtype='f4')
    for lib in sorted(set(libs)):
        k=libs==lib;current[k]=official_matrix(root/'source-archives'/P/('paired-controls-'+lib),ids[k],allgenes)[0]
    known=np.isfinite(current[:,:cut]);raw=np.where(known,current[:,:cut],default[:cut]);changed=raw.copy();local={};shift=np.empty((len(ids),len(genes)),dtype='f4')
    for lib in sorted(set(libs)):
        for f in np.unique(folds):
            ignore=(libs==lib)&(folds!=f);target=(libs==lib)&(folds==f)
            if set(patients[ignore])&set(patients[target]):raise ValueError('Control calibration donor leakage')
            if not target.any():continue
            bank,changed[target],shift[target]=local_components(current[ignore],historical_rows[ignore],raw[target],known[target],cut,default)
            for name,value in bank.items():local.setdefault(name,np.empty_like(shift))[target]=value
    q=np.vstack([raw,changed]);mix_ids=np.tile(ids,2);variants=np.repeat(['raw','paired'],len(ids))
    np.savez_compressed(a/'control_query.npz',test_pilot=q,pilot=pilot,ids=mix_ids)
    np.savez_compressed(a/'control_data.npz',genes=genes,ids=ids,patients=patients,keep=keep,folds=folds,votes=votes,raw=raw,adjusted=changed,shift=shift,current_y=current[:,cut:],bins=bins,local_names=list(local),local=np.stack(list(local.values())))
    np.savez_compressed(a/'rf_job.npz',genes=genes,features=features,tree_counts=trees,train=train[keep],y=y[keep],query=q,ids=mix_ids,variants=variants)
    print('Training patients',keep.sum(),'unique controls',len(set(patients)),'screens',len(ids))


def bases(root):
    p,a,v=data_paths(root)
    with np.load(a/'control_data.npz') as d,np.load(v/'refit_author_query.npz') as r,np.load(p/'history.npz') as h,np.load(p/'project_all.npz') as m:
        keep=d['keep'];f=r['features'];x=r['train'][keep];y=r['y'][keep];geo=r['genes'];mix=honest_historical(x,y,h['tissues'][keep],f);raw=component_forecasts(x,y,d['raw'],f);changed=component_forecasts(x,y,d['adjusted'],f)
        ctrl=assemble_components(raw,changed,d['shift'],dict(zip(d['local_names'],d['local'])),mix)
    names=list(ctrl);np.savez_compressed(a/'project_control_components.npz',names=names,forecasts=np.stack([ctrl[n] for n in names]))
    # The published deployment export restores the same fitted controls for new
    # donors, without refitting any reference weights.
    with np.load(p/'paired_parameters.npz') as c,np.load(p/'paired_project.npz') as cm,np.load(p/'paired_query.npz') as qq,np.load(p/'portable-library/calibration.npz') as cal:
        ids=qq['ids'];labels=qq['library'];libidx=axis_map(c['libraries'],labels);shift=c['shift'][libidx];local={}
        query_parts=[]
        for cohort in (P,S):
            with np.load(root/'analyses'/cohort/'inputs.npz') as incoming:query_parts.append(incoming['test_pilot'])
        query=np.vstack(query_parts)
        for ilib in sorted(set(libidx)):
            rows=libidx==ilib;prefix=str(ilib)+'_'
            standardized=np.clip((query[rows]-cal[prefix+'mean_x'])/cal[prefix+'sd'],-6,6)
            cross=standardized@cal[prefix+'z'].T/len(cal['pilot'])
            local_group={'local_median':cal[prefix+'center'],'local_mean':cal[prefix+'mean_y']}
            for r in (.25,4.,16.):local_group['local_ridge_'+str(r)]=local_group['local_mean']+cross@cal[prefix+'dual_'+str(r)]
            for name,val in local_group.items():local.setdefault(name,np.empty_like(shift))[rows]=val
        shifted=dict(zip(cm['names'],cm['forecasts']));raws=[]
        for cohort in (P,S):
            with np.load(root/'analyses'/cohort/'project_all.npz') as z:raws.append(dict(zip(z['names'],z['forecasts'])))
        original={n:np.vstack([b[n] for b in raws]) for n in raws[0]}
        held=dict(local)
        for tag,key in [('source_project','project'),('source_ridge100','ridge_100'),('source_pc8','pc8'),('source_median','median')]:
            held[tag]=original[key];held[tag+'_output_shift']=original[key]+shift;held[tag+'_both_shifts']=shifted[key]+shift
    np.savez_compressed(a/'project_held_components.npz',ids=ids,names=names,shift=shift,forecasts=np.stack([held[n] for n in names]).astype('f4'))


def samples(observed,bins,votes):
    rng=np.random.default_rng(703927);rows=[];cols=[]
    for group in range(4):
        available=np.isfinite(observed)&(bins==group)
        budget=min(1800,2*int(np.min(available.sum(1)/votes)//2))
        for i,vote in enumerate(votes):
            selected=rng.choice(np.flatnonzero(available[i]),int(budget*vote),replace=False);rows.extend([i]*len(selected));cols.extend(selected)
    return np.array(rows),np.array(cols)


def model_variants(a,p,root,genes,keep):
    with np.load(a/'rf_controls.npz') as z:
        np.testing.assert_array_equal(z['genes'],genes);rf=z['predictions']
    f0=[];f1=[]
    for key in (P,S):
        with np.load(root/'analyses'/key/'refit.npz') as b:
            np.testing.assert_array_equal(b['genes'],genes);f0.append(b['predictions']);f1.append(b['paired_predictions'])
    length=len(rf)//2;yield 'modern_RF',rf[:length],rf[length:],np.vstack(f0),np.vstack(f1)
    with np.load(p/'history.npz') as h:historic=h['train_y'][:,axis_map(h['targets'],genes)]
    for stem in ('authored','authored_native_units'):
        with np.load(a/(stem+'.npz')) as z:ctrl=z['predictions'][:,axis_map(z['genes'],genes)]
        with np.load(p/(stem+'.npz')) as z:v=z['predictions'][:,axis_map(z['genes'],genes)];fit=output_fit(v[:len(historic)][keep],historic[keep]);first=v[len(historic):]
        with np.load(root/'analyses'/S/(stem+'.npz')) as z:secondary=z['predictions'][:,axis_map(z['genes'],genes)]
        with np.load(p/'paired-forests'/(stem+'.npz')) as z:changed=z['predictions'][:,axis_map(z['genes'],genes)]
        raw=np.vstack([first,secondary])
        for suffix in ('native','affine40'):
            cv=calibrations(ctrl,fit)[suffix];yield stem+'_'+suffix,cv[:length],cv[length:],calibrations(raw,fit)[suffix],calibrations(changed,fit)[suffix]


def register(root,ablation=False):
    p,a,v=data_paths(root);dest=a/('source_ablation.npz' if ablation else 'symmetric_forecasts.npz');seal=a/('source_ablation_seal.json' if ablation else 'forecast_seal.json')
    if seal.exists():raise FileExistsError(seal)
    with np.load(a/'control_data.npz') as d,np.load(a/'project_control_components.npz') as c,np.load(a/'project_held_components.npz') as q:
        names=c['names'].tolist();basec=dict(zip(names,c['forecasts']));baseq=dict(zip(names,q['forecasts']));y=d['current_y'];bins=d['bins'];genes=d['genes'];keep=d['keep'];ids=q['ids'];control_shift=d['shift'];held_shift=q['shift'];r,j=samples(y,bins,d['votes'])
    forecasts={};specs={}
    def add(label,bc,bq):
        names=list(bc);sample=np.stack([bc[n][r,j] for n in names],axis=1);w,g=fit_weights(sample,y,r,j,bins);pred=np.stack([bq[n] for n in names]).astype('f4')
        forecasts[label+'_fitted']=np.einsum('gm,mig->ig',w[bins],pred).astype('f4');forecasts[label+'_pooled']=np.einsum('m,mig->ig',g,pred).astype('f4');specs[label]=dict(components=names,weights=w.tolist(),pooled=g.tolist())
    add('replayed_project',basec,baseq)
    with np.load(p/'control_fit_equal_votes.npz') as z:
        original=z['predictions'][z['methods'].tolist().index('control_fitted')]
        replay_error=float(np.max(np.abs(forecasts['replayed_project_fitted']-original)))
        if replay_error>2e-5:raise ValueError('Original calibration could not be reproduced: '+str(replay_error))
    fullc=dict(basec);fullq=dict(baseq)
    for name,c0,c1,q0,q1 in model_variants(a,p,root,genes,keep):
        dc=dict(basec);dq=dict(baseq)
        for suffix,cf,pf in [('',c0,q0),('_output_shift',c0+control_shift,q0+held_shift),('_both_shifts',c1+control_shift,q1+held_shift)]:
            dc['source_project'+suffix]=cf.astype('f4');dq['source_project'+suffix]=pf.astype('f4');fullc[name+suffix]=dc['source_project'+suffix];fullq[name+suffix]=dq['source_project'+suffix]
        if not ablation:add(name,dc,dq)
    if ablation:
        for label,prefix in [('without_project','source_project'),('without_modern','modern_RF'),('without_public','authored'),('without_local','local_')]:
            add(label,{n:fullc[n] for n in fullc if not n.startswith(prefix)},{n:fullq[n] for n in fullq if not n.startswith(prefix)})
    add('local_only',{n:basec[n] for n in basec if n.startswith('local_')},{n:baseq[n] for n in basec if n.startswith('local_')})
    add('shared_no_project',{n:basec[n] for n in basec if not n.startswith('source_project')},{n:baseq[n] for n in baseq if not n.startswith('source_project')})
    add('unrestricted',fullc,fullq)
    np.savez_compressed(dest,genes=genes,ids=ids,names=list(forecasts),forecasts=np.stack(list(forecasts.values())))
    seal.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),post_unblinding=True,forecast_sha256=hash_file(dest),project_replay_max=replay_error,weights=specs,
             materials={p.name:hash_file(p) for p in (a/'control_data.npz',a/'rf_job.npz',a/'rf_controls.npz',a/'authored.npz',a/'authored_native_units.npz',a/'project_control_components.npz',a/'project_held_components.npz')}),indent=2)+'\n')
    print('Frozen',len(specs),len(forecasts),replay_error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['query','bases','authored','authored_native_units','register','ablation']);p.add_argument('root',type=Path);args=p.parse_args()
    with threadpool_limits(3):
        if args.stage.startswith('authored'):
            src,out,_=data_paths(args.root);authored(args.root,native_units=args.stage.endswith('_native_units'),extra_query=out/'control_query.npz',output_dir=out)
        else:{'query':query,'bases':bases,'register':register,'ablation':lambda r:register(r,True)}[args.stage](args.root)
