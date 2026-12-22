"""Fit convex mixtures with library-specific or shared weights under nested donor validation."""
import argparse
from datetime import datetime,timezone
from functools import lru_cache
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from organoid_trplet import digest
from pancrispr_control_fit import control_folds
from pancrispr_matched_library import matched_delta

ALPHAS=(0.,.5,1.)
METHODS=('library_nested_selected','library_weights_shared','library_weights_half','library_weights_separate')


def choose_alpha(errors,libraries,votes):
    chosen={}
    for lib in sorted(set(libraries)):
        rows=libraries==lib
        chosen[str(lib)]=ALPHAS[int(np.argmin(np.average(errors[rows],weights=votes[rows],axis=0)))]
    return chosen


def linear_source(x,y):
    fill=np.nanmedian(x,axis=0)
    x=np.where(np.isfinite(x),x,fill)
    y=np.where(np.isfinite(y),y,np.nanmedian(y,axis=0))
    center=x.mean(0)
    sd=np.maximum(x.std(0),.035)
    z=np.clip((x-center)/sd,-6,6)
    ym=y.mean(0)
    val,vec=np.linalg.eigh(z.T@z)
    vec=vec[:,::-1];val=val[::-1]
    cross=vec.T@(z.T@(y-ym))
    return dict(fill=fill,center=center,sd=sd,ym=ym,ridge=vec@(cross/(val[:,None]+100)),pc=vec[:,:8]@(cross[:8]/(val[:8,None]+20)))


def source_at(model,pilot):
    x=np.where(np.isfinite(pilot),pilot,model['fill'])
    z=np.clip((x-model['center'])/model['sd'],-6,6)
    return model['ym']+z@model['ridge'],model['ym']+z@model['pc']


def local_fit(old,new,pilot_count,default):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        shift,_=matched_delta(old,new)
        center=np.nanmedian(new,axis=0)
    center=np.where(np.isfinite(center),center,default)
    filled=np.where(np.isfinite(new),new,center)
    x=filled[:,:pilot_count]
    y=filled[:,pilot_count:]
    mx=x.mean(0)
    sd=np.maximum(x.std(0),.035)
    z=np.clip((x-mx)/sd,-6,6)
    k=z@z.T/pilot_count
    ym=y.mean(0)
    return dict(input_shift=shift[:pilot_count],out_shift=shift[pilot_count:],median=center[pilot_count:],pilot=center[:pilot_count],
                mx=mx,sd=sd,z=z,ym=ym,dual=[np.linalg.solve(k+r*np.eye(len(k)),y-ym).astype('f4') for r in (.25,4.,16.)])


def parts(source,cal,pilot,raw,columns):
    """Return base forecasts on the requested per-patient gene columns or full gene panel."""
    known=np.isfinite(pilot)
    x=np.where(known,pilot,cal['pilot'])
    z=np.clip((x-cal['mx'])/cal['sd'],-6,6)
    kernel=z@cal['z'].T/x.shape[1]
    translated=np.where(known,x-cal['input_shift'],np.nan)
    ridge,pc=source_at(source,translated)
    shape=raw.shape[1:]
    def select(matrix):
        view=np.broadcast_to(matrix,shape)
        return view if columns is None else np.take_along_axis(view,columns,axis=1)
    offset=select(cal['out_shift'])
    base=[select(v) for v in raw]
    components=base+[v+offset for v in base]+[select(ridge)+offset,select(pc)+offset,select(cal['median']),select(cal['ym'])]
    for dual in cal['dual']:
        components.append(select(cal['ym']+kernel@dual))
    return np.stack(components,axis=-1).astype('f4')


def target_sample(y,bins,votes,count,seed):
    rng=np.random.default_rng(seed)
    allcols=[]
    for i in range(len(votes)):
        cols=[]
        for b in range(4):
            eligible=np.flatnonzero((bins==b)&np.isfinite(y[i]))
            if len(eligible)<count:
                raise ValueError('Insufficient finite control targets')
            cols.extend(rng.choice(eligible,count,replace=False))
        allcols.append(cols)
    return np.asarray(allcols)


def weights(design,y,columns,bins,votes):
    # Give the patient screened by both libraries the same aggregate voting weight.
    n_per_bin=columns.shape[1]//4
    keep=np.tile(np.arange(n_per_bin),(len(columns),4))<np.rint(n_per_bin*votes[:,None]).astype(int)
    x=design[keep]
    truth=np.take_along_axis(y,columns,axis=1)[keep]
    labels=bins[columns][keep]
    def convex(features,actual,initial):
        # All component means enter with weights summing to one. Subtract the
        # common row prediction to improve conditioning of the simplex problem.
        center=features.mean(1).astype(float)
        design=features.astype(float)-center[:,None]
        target=actual-center
        def loss(w):
            residual=design@w-target
            magnitude=np.sqrt(residual**2+1e-6)
            return magnitude.mean(),design.T@(residual/magnitude)/len(target)
        solved=minimize(loss,initial,jac=True,method='SLSQP',bounds=[(0,1)]*len(initial),
                        constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                        options={'maxiter':600,'ftol':1e-8})
        if not solved.success:
            raise ValueError('Historical-only calibration failed: '+solved.message)
        value=np.clip(solved.x,0,1)
        return value/value.sum()
    initial=np.full(x.shape[1],1/x.shape[1])
    global_w=convex(x,truth,initial)
    return np.stack([.75*convex(x[labels==g],truth[labels==g],global_w)+.25*global_w for g in range(4)])


def nested(d,control_names,raw):
    """Build every nuisance on the training folds allowed at each validation level."""
    x=d['x'];y=d['y'];c=d['cvalues'];old=d['cold'];pilot_count=x.shape[1];cy=c[:,pilot_count:]
    mask=d['noncontrol'];patients=d['cpatients'];libs=d['clibs'];fold,votes=control_folds(patients)
    folds=tuple(sorted(set(map(int,fold))))
    if len(folds)!=5:
        raise ValueError('The registered control folds changed')
    source=linear_source(x[mask],y[mask])
    def spread(y):
        s=np.nanstd(y,axis=0)
        return np.searchsorted(np.quantile(s,[.25,.5,.75]),s)
    # Fix the target bins from source donors outside every calibration fold.
    # A control's old target values must not help set its own bin assignment.
    bins=spread(y[mask])
    default=np.r_[source['fill'],np.nanmedian(y[mask],axis=0)]
    train_col=target_sample(cy,bins,votes,96,558193)
    test_col=target_sample(cy,bins,votes,256,558194)
    names=[*control_names,*[n+'_output_shift' for n in control_names],'ridge100_both_shifts','pc8_both_shifts',
           'local_median','local_mean','local_ridge_0.25','local_ridge_4.0','local_ridge_16.0']
    @lru_cache(maxsize=32)
    def calibration(ref,lib):
        use=np.isin(fold,ref)&(libs==lib)
        return local_fit(old[use],c[use],pilot_count,default)
    def sampled(ref,target,columns):
        rows=np.flatnonzero(fold==target)
        out=np.empty((len(rows),columns.shape[1],len(names)),dtype='f4')
        for lib in np.unique(libs[rows]):
            ix=np.flatnonzero(libs[rows]==lib)
            actual=rows[ix]
            out[ix]=parts(source,calibration(ref,lib),c[actual,:pilot_count],raw[:,actual],columns[actual])
        return rows,out
    @lru_cache(maxsize=None)
    def fit(ref):
        design=[];used=[]
        for f in ref:
            smaller=tuple(j for j in ref if j!=f)
            rows,features=sampled(smaller,f,train_col)
            design.extend(features);used.extend(rows)
        used=np.asarray(used);features=np.asarray(design)
        all_w=weights(features,cy[used],train_col[used],bins,votes[used])
        lib_w={}
        for lib in np.unique(libs):
            keep=libs[used]==lib;ix=used[keep]
            lib_w[str(lib)]=weights(features[keep],cy[ix],train_col[ix],bins,votes[ix])
        return all_w,lib_w
    @lru_cache(maxsize=None)
    def losses(ref,target):
        rows,features=sampled(ref,target,test_col)
        global_w,lib_w=fit(ref)
        b=bins[test_col[rows]]
        prediction=np.einsum('rkm,rkm->rk',features,global_w[b])
        separate=np.empty_like(prediction)
        for lib in np.unique(libs[rows]):
            use=libs[rows]==lib
            separate[use]=np.einsum('rkm,rkm->rk',features[use],lib_w[lib][b[use]])
        truth=np.take_along_axis(cy[rows],test_col[rows],axis=1)
        return rows,np.stack([np.abs(truth-((1-alpha)*prediction+alpha*separate)).mean(1) for alpha in ALPHAS],axis=1)
    def val_matrix(training):
        errors=np.full((len(libs),3),np.nan)
        for i in training:
            ref=tuple(j for j in training if j!=i)
            idx,block=losses(ref,i)
            errors[idx]=block
        return errors
    oof=val_matrix(folds)
    chosen=choose_alpha(oof,libs,votes)
    nested_losses=np.empty(len(libs))
    nested_alpha={}
    for held in folds:
        training=tuple(f for f in folds if f!=held)
        inner=val_matrix(training)
        inside=np.isin(fold,training)
        selected=choose_alpha(inner[inside],libs[inside],votes[inside])
        nested_alpha[str(held)]=selected
        for lib,alpha in selected.items():
            ix=(fold==held)&(libs==lib)
            nested_losses[ix]=oof[ix,ALPHAS.index(alpha)]
    shared,local=fit(folds)
    report=dict(methods=list(METHODS),components=names,patients=patients.tolist(),library=libs.tolist(),folds=fold.tolist(),votes=votes.tolist(),
                selected=chosen,outer_selected=nested_alpha,outer_nested_errors=nested_losses.tolist(),shared_half_separate_oof=oof.tolist(),
                train_targets_per_variability_bin=96,validation_targets_per_variability_bin=256)
    final_cals={lib:calibration(folds,lib) for lib in np.unique(libs)}
    return shared,local,bins,chosen,final_cals,report


def apply(d,raw_query,shared,local,bins,chosen,cal):
    source=linear_source(d['x'],d['y'])
    libs=d['qlibs'];pilot=d['qraw'];out=np.empty((4,len(libs),len(bins)),dtype='f4')
    for lib in np.unique(libs):
        rows=np.flatnonzero(libs==lib)
        for start in range(0,len(rows),12):
            ix=rows[start:start+12]
            features=parts(source,cal[lib],pilot[ix],raw_query[:,ix],None)
            common=np.einsum('rgm,gm->rg',features,shared[bins])
            specific=np.einsum('rgm,gm->rg',features,local[lib][bins])
            for j,alpha in enumerate([chosen[lib],*ALPHAS]):
                out[j,ix]=(1-alpha)*common+alpha*specific
    return out


def run(folder):
    if (folder/'library_shrink_seal.json').exists():
        raise FileExistsError('Library-specific forecast already sealed')
    with np.load(folder/'development.npz') as z,np.load(folder/'control_sources.npz') as c,np.load(folder/'query_sources.npz') as q:
        d={k:z[k] for k in z.files};names=c['names'].tolist()
        masks={k:q[k] for k in ('eligible','registered_panel') if k in q}
        for h,ids in [(c,d['cids']),(q,d['qids'])]:
            np.testing.assert_array_equal(h['genes'],d['genes'])
            np.testing.assert_array_equal(h['ids'],ids)
            np.testing.assert_array_equal(h['names'],names)
            for key,mask in masks.items():
                np.testing.assert_array_equal(h[key],mask)
        shared,local,bins,chosen,cal,report=nested(d,names,c['raw'])
        output=apply(d,q['raw'],shared,local,bins,chosen,cal)
        if not np.isfinite(output).all():
            raise ValueError('Nonfinite numerical forecast')
    fit_file=folder/'library_shrink_fit.npz'
    np.savez_compressed(fit_file,genes=d['genes'],bins=bins,libraries=sorted(local),shared=shared,separate=np.stack([local[k] for k in sorted(local)]),
                        components=report['components'],alphas=[chosen[k] for k in sorted(local)])
    dest=folder/'library_shrink_forecasts.npz'
    np.savez_compressed(dest,genes=d['genes'],ids=d['qids'],library=d['qlibs'],methods=METHODS,forecasts=output,**masks)
    report.update(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=digest(dest),fit_sha256=digest(fit_file),historical=len(d['patients']),
                  historical_without_controls=int(d['noncontrol'].sum()),receiving=len(d['qids']),
                  sources={name:digest(folder/name) for name in ('development.npz','control_sources.npz','query_sources.npz')})
    (folder/'library_shrink_seal.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Selected library coefficients',chosen,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    with threadpool_limits(3):
        run(parser.parse_args().folder)
