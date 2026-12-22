"""Fit and select a rare-dependency prediction head using earlier, donor-excluded controls."""
import argparse
from datetime import datetime,timezone
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_control_fit import control_folds
from pancrispr_landmark_data import STUDY as PRIMARY
from pancrispr_matched_library import SECOND
from pancrispr_selective import hit_rates
from predict_pancrispr_rare import forecasts,logodds,probability_below,sigmoid,source_predictions

STUDY='2026-12-05-pancrispr-rare-head'
CHOICES=('residual_cdf_eb','conditional_logistic','binary_ridge','local_kernel','equal_risk','empirical_bayes','continuous_z')


def loo_predictions(x,y,penalty):
    centered=x-x.mean(0)
    inverse=np.linalg.inv(centered.T@centered+penalty*np.eye(x.shape[1],dtype=x.dtype))
    projection=centered@inverse
    mean=y.mean(0)
    coefficients=projection.T@(y-mean)
    fit=mean+centered@coefficients
    leverage=1/len(x)+(projection*centered).sum(1)
    held=y-(y-fit)/(1-leverage[:,None])
    return mean,coefficients,held


def fit_source(x,y):
    available=np.isfinite(y)
    n=available.sum(0)
    if min(n)<.85*len(y):
        raise ValueError('Historical target has inadequate coverage')
    mean=np.nanmean(y,axis=0)
    sd=np.maximum(np.nanstd(y,axis=0),.06)
    yfill=np.where(available,y,mean).astype('f4')
    events=(y<-.5).astype('f4')
    prevalence=events.sum(0)/n
    # Values for targets without a measurement do not contribute to the target
    # frequency. For the linear solver their response equals the fitted intercept.
    eventfill=np.where(available,events,prevalence).astype('f4')
    freq=(events.sum(0)+.5)/(n+1)
    xmedian=np.nanmedian(x,axis=0)
    x=np.where(np.isfinite(x),x,xmedian).astype('f4')
    xmean=x.mean(0)
    xsd=np.maximum(x.std(0),.035)
    z=np.clip((x-xmean)/xsd,-6,6)
    _,continuous,loo=loo_predictions(z,yfill,100)
    _,event,held_events=loo_predictions(z,eventfill,200)
    residuals=np.where(available,y-loo,np.inf)
    # Fit the low-dimensional probability calibration from patient-LOO estimates.
    # Gene prevalence in each logistic training example also excludes its own label.
    rng=np.random.default_rng(411037)
    row,col=np.unravel_index(rng.choice(y.size,min(600000,y.size),replace=False),y.shape)
    keep=available[row,col]
    row,col=row[keep],col[keep]
    actual=events[row,col]
    prior=(events.sum(0)[col]-actual+.5)/n[col]
    base=(mean[col]*n[col]-y[row,col])/(n[col]-1)
    feature=np.column_stack([np.ones(len(row)),logodds(prior),(base-loo[row,col])/sd[col],
                             (held_events[row,col]-prior)/np.maximum(np.sqrt(prior*(1-prior)),.05)])
    def objective(b):
        linear=feature@b
        return np.mean(np.logaddexp(0,linear)-actual*linear),feature.T@(sigmoid(linear)-actual)/len(row)
    solution=minimize(objective,np.array([0.,1.,1.,1.]),jac=True,method='L-BFGS-B')
    if not solution.success:
        raise ValueError('Historical probability calibration failed')
    return dict(xmean=xmean,xsd=xsd,xmedian=xmedian,zmean=z.mean(0),mean=mean,sd=sd,frequency=freq,prevalence=prevalence,n=n,
                continuous=continuous,event=event,residuals=np.ascontiguousarray(np.sort(residuals,axis=0).T),logistic=solution.x)


def fit_library(model,x,y,old_x,old_y):
    input_shift=np.nanmedian(x-old_x,axis=0)
    input_shift=np.nan_to_num(input_shift)
    shift=np.nan_to_num(np.nanmedian(y-old_y,axis=0))
    current=np.where(np.isfinite(x),x,model['xmedian']+input_shift)
    effect,_,_,lift=source_predictions(model,current-input_shift)
    observed=np.isfinite(y)
    n=observed.sum(0)
    events=(y<-.5).astype('f4')
    histprob=probability_below(model['residuals'],model['n'],(-.5-model['mean']-shift)[None,:])[0]
    prior=(events.sum(0)+18*histprob)/(n+18)
    centered=effect+shift
    residual=np.where(observed,y-centered,np.inf)
    mean=np.divide(np.where(observed,y,0).sum(0),n,out=shift.copy(),where=n>0)
    var_sum=np.where(observed,(y-mean)**2,0).sum(0)
    sd=np.maximum(np.sqrt((var_sum+18*model['sd']**2)/(np.maximum(n-1,0)+18)),.06)
    xmean=current.mean(0)
    z=np.clip((current-xmean)/model['xsd'],-6,6)
    kernel=z@z.T/current.shape[1]
    correction=np.linalg.solve(kernel+2*np.eye(len(z)),np.where(observed,events-sigmoid(logodds(prior)+lift),0))
    return dict(input_shift=input_shift,shift=shift,n=n,prior=prior,sd=sd,xmean=xmean,local_z=z,correction=correction,
                residuals=np.ascontiguousarray(np.sort(residual,axis=0).T))


def old_control_data(root,controls,pilot,genes):
    requested=np.r_[pilot,genes]
    matrices={}
    for lib,group in controls.groupby('Library'):
        source=root/'source-archives'/PRIMARY/('paired-controls-'+lib)
        seal=json.loads((source/'requests.json').read_text())
        if set(seal['samples'])!=set(group.ScreenID):
            raise ValueError('Control input donors changed')
        values={}
        for rec in seal['blocks']:
            file=source/rec['name']
            if digest(file)!=rec['sha256']:
                raise ValueError('Archived calibration data changed')
            values.update(json.loads(gzip.decompress(file.read_bytes())))
        matrix=np.array([[values[g].get(sample) for g in requested] for sample in group.ScreenID],dtype='f4')
        matrices.update(zip(group.ScreenID,matrix))
    return np.array([matrices[s] for s in controls.ScreenID])


def fit(root):
    a=root/'analyses'
    primary=a/PRIMARY
    study=a/STUDY
    study.mkdir(exist_ok=True)
    if (study/'model.json').exists():
        raise FileExistsError('Rare-head training has already been frozen')
    controls=pd.read_csv(primary/'paired_controls_roster.csv')
    with np.load(primary/'history.npz') as h,np.load(primary/'global_forecasts.npz') as b:
        genes=b['genes']
        pilot=h['pilot']
        patients=h['patients']
        old_x=h['train_pilot']
        old_y=h['train_y'][:,axis_map(h['targets'],genes)]
    current=old_control_data(root,controls,pilot,genes)
    x=current[:,:len(pilot)]
    y=current[:,len(pilot):]
    ci=axis_map(patients,controls.PatientID)
    clean=~np.isin(patients,controls.PatientID)
    train_model=fit_source(old_x[clean],old_y[clean])
    fold,vote=control_folds(controls.PatientID.to_numpy(str))
    scores={}
    def make_lab(lib,mask):
        use=(controls.Library==lib).to_numpy()&mask
        return fit_library(train_model,x[use],y[use],old_x[ci[use]],old_y[ci[use]])
    for lib in sorted(set(controls.Library)):
        for f in np.unique(fold):
            keep=(controls.Library==lib).to_numpy()&(fold==f)
            lab=make_lab(lib,fold!=f)
            query=np.where(np.isfinite(x[keep]),x[keep],train_model['xmedian']+lab['input_shift'])
            for name,p in forecasts(train_model,lab,query).items():
                score=scores.setdefault(name,np.empty(len(controls)))
                score[keep]=hit_rates(-p,y[keep],train_model['prevalence']<=.1)
    objective={n:float(np.average(v,weights=vote)) for n,v in scores.items()}
    selected=max(CHOICES,key=lambda n:objective[n])
    model=fit_source(old_x,old_y)
    np.savez_compressed(study/'historical.npz',genes=genes,pilot=pilot,**model)
    hashes={'historical.npz':digest(study/'historical.npz')}
    for lib in sorted(set(controls.Library)):
        name='library_'+lib+'.npz'
        np.savez_compressed(study/name,**make_lab(lib,np.ones(len(controls),bool)))
        hashes[name]=digest(study/name)
    out=dict(utc=datetime.now(timezone.utc).isoformat(),selected=selected,libraries=sorted(set(controls.Library)),choices=list(CHOICES),
             objective=objective,source_fitting_donors=int(clean.sum()),final_historical=len(patients),controls=list(controls.PatientID),
             screens=list(controls.ScreenID),control_folds=fold.tolist(),per_screen={n:p.tolist() for n,p in scores.items()},
             model_hashes=hashes,targets=len(genes),pilot=len(pilot))
    (study/'model.json').write_text(json.dumps(out,indent=2)+'\n')
    print(selected,objective,flush=True)


def predict_file(study,source,folder,destination):
    with np.load(folder/'inputs.npz') as q:
        np.testing.assert_array_equal(q['pilot'],source['pilot'])
        if 'fitness' in q:
            x=q['fitness']
            available=np.isfinite(x)
        else:
            x=q['test_pilot']
            available=q['measured_pilot']
        ids=q['ids']
        primary=q['primary'] if 'primary' in q else np.ones(len(ids),dtype=bool)
        if (available.mean(1)<.9).any():
            raise ValueError('Insufficient pilot coverage')
    libs=pd.read_csv(folder/'roster.csv').set_index('ScreenID').loc[ids].Library.to_numpy(str)
    results={}
    sd=np.empty((len(x),len(source['genes'])),dtype='f4')
    for lib in np.unique(libs):
        group=libs==lib
        with np.load(study/('library_'+lib+'.npz')) as file:
            params={k:file[k] for k in file.files}
        query=np.where(available[group],x[group],source['xmedian']+params['input_shift'])
        bank=forecasts(source,params,query)
        sd[group]=params['sd']
        for name,p in bank.items():
            results.setdefault(name,np.empty(sd.shape,dtype='f4'))[group]=p
    np.savez_compressed(destination,ids=ids,primary=primary,library=libs,genes=source['genes'],prevalence=source['prevalence'],methods=list(results),
                        probability=np.stack(list(results.values())),sd=sd)


def freeze(root):
    a=root/'analyses'
    study=a/STUDY
    metadata=json.loads((study/'model.json').read_text())
    if (study/'forecast_seal.json').exists():
        raise FileExistsError('Rare-head cohort forecasts already sealed')
    for fn,h in metadata['model_hashes'].items():
        if digest(study/fn)!=h:
            raise ValueError('Fitted rare-head file changed')
    outputs={}
    with np.load(study/'historical.npz') as loaded:
        source={k:loaded[k] for k in loaded.files}
        for cohort,suffix in ((PRIMARY,'primary'),(SECOND,'second')):
            file=study/(suffix+'.npz')
            predict_file(study,source,a/cohort,file)
            outputs[suffix]=digest(file)
    lock=dict(utc=datetime.now(timezone.utc).isoformat(),model_sha256=digest(study/'model.json'),selected=metadata['selected'],outputs=outputs)
    (study/'forecast_seal.json').write_text(json.dumps(lock,indent=2)+'\n')


def freeze_additional(root,cohort):
    study=root/'analyses'/STUDY
    folder=root/'analyses'/cohort
    dest=study/(cohort+'.npz')
    if dest.exists() or dest.with_suffix('.json').exists():
        raise FileExistsError('Additional cohort forecast already sealed')
    lock=json.loads((study/'forecast_seal.json').read_text())
    model_file=study/'model.json'
    if digest(model_file)!=lock['model_sha256']:
        raise ValueError('Selected model or parameter receipts differ')
    metadata=json.loads(model_file.read_text())
    for name,h in metadata['model_hashes'].items():
        if digest(study/name)!=h:
            raise ValueError('A source or library parameter changed')
    if (folder/'held.npz').exists():
        raise ValueError('Additional nonlandmark outcomes are already present')
    with np.load(study/'historical.npz') as packed:
        predict_file(study,{k:packed[k] for k in packed.files},folder,dest)
    out=dict(utc=datetime.now(timezone.utc).isoformat(),cohort=cohort,model_sha256=lock['model_sha256'],
             selected=metadata['selected'],forecast_sha256=digest(dest),input_sha256=digest(folder/'inputs.npz'),
             roster_sha256=digest(folder/'roster.csv'))
    dest.with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fit','freeze','additional'])
    parser.add_argument('root',type=Path)
    parser.add_argument('--cohort')
    args=parser.parse_args()
    with threadpool_limits(3):
        if args.stage=='additional':
            freeze_additional(args.root,args.cohort)
        else:
            (fit if args.stage=='fit' else freeze)(args.root)
