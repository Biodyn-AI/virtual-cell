"""Fit donor-held organoid calibration using a row-restricted receiving-laboratory training file."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from organoid_fitness_score import patient_means
from organoid_trplet import FIGURE_GENES,digest
from organoid_trplet_score import axis_map,forecast_file


def read_outcome_rows(release, requested):
    """Seek directly to selected NPY rows without materializing any unrequested assay values."""
    with np.load(release) as metadata:
        rows=axis_map(metadata['model'],requested)
    if len(set(rows))!=len(rows):
        raise ValueError('Repeated requested model')
    with zipfile.ZipFile(release) as archive, archive.open('gene_effect.npy') as stream:
        version=np.lib.format.read_magic(stream)
        read_header={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}[version]
        shape,fortran,dtype=read_header(stream)
        if fortran or len(shape)!=2 or dtype.hasobject:
            raise ValueError('Unsupported numeric screen matrix')
        start=stream.tell();stride=shape[1]*dtype.itemsize
        out=np.empty((len(rows),shape[1]),dtype=dtype)
        for position in np.argsort(rows):
            stream.seek(start+int(rows[position])*stride)
            # Only these requested rows become numerical arrays.
            out[position]=np.frombuffer(stream.read(stride),dtype=dtype,count=shape[1])
    return out


def extract(studies,src,index,out,donor_map=None):
    previous=studies/'2026-11-30-organoid-published'
    base=studies/'2026-12-05-organoid-genome-by-patient'
    published=studies/'2026-12-05-organoid-trplet'
    release=index/'organoid_94_gene_effect.npz'
    receipt=json.loads(release.with_suffix('.receipt.json').read_text())
    if receipt['sha256']!=digest(release):raise ValueError('Changed public screen matrix')
    with np.load(previous/'bridge.npz') as b:
        ids,groups=(b[k] for k in ('br_ids','br_group'))
    exposed=json.loads((published/'coverage.json').read_text())['identified_source_exposure']
    calibration=np.isin(ids,exposed)
    if calibration.sum()!=40 or len(set(groups[calibration]))!=39 or len(set(groups[~calibration]))!=44:
        raise ValueError('Changed prior-exposure donor split')
    if set(groups[calibration]) & set(groups[~calibration]):
        raise ValueError('A documented donor crosses the calibration split')
    if donor_map is not None:
        current=pd.read_csv(donor_map).set_index('ManuscriptModelID',verify_integrity=True).loc[ids]
        if current.PatientID.isna().any():raise ValueError('Missing current donor ID')
        groups=current.PatientID.to_numpy(str)
        if (len(set(groups[calibration]))!=36 or len(set(groups[~calibration]))!=44 or
                set(groups[calibration])&set(groups[~calibration])):
            raise ValueError('Unexpected current donor grouping or overlap')
    allowed_seal=json.loads((base/'seal.json').read_text())['files']
    if digest(base/'axes.npz')!=allowed_seal['axes.npz']:raise ValueError('Changed starting axes')
    with np.load(base/'axes.npz') as b:
        full_genes=b['genes'];source_ids=b['ids'];tissue=b['tissues'][axis_map(source_ids,ids)]
        allowed=b['eligible']
    with np.load(release) as raw:
        release_genes=raw['symbol'];raw_ids=raw['model'];screens=raw['screen']
    meta=pd.read_csv(src/'screen_metadata.csv')
    meta=meta[meta.IsNextGen & meta.PassesQC & meta.ScreenType.eq('3DO')].set_index('ModelID')
    if not meta.index.is_unique or not np.array_equal(screens[axis_map(raw_ids,ids)],meta.loc[ids,'ScreenID']):
        raise ValueError('Mismatch in manuscript screen provenance')
    if donor_map is not None and not np.array_equal(current.ScreenID,meta.loc[ids,'ScreenID']):
        raise ValueError('Current donor map covers different screening assays')
    counts=pd.Series(release_genes).value_counts()
    mini=set(pd.read_csv(src/'minipool_candidate_classes.csv',usecols=['gene']).gene)
    genes=full_genes[allowed & np.isin(full_genes,counts[counts==1].index) & ~np.isin(full_genes,list(mini|FIGURE_GENES))]
    rg=pd.Index(release_genes)
    unique=~rg.duplicated(keep=False)
    cut=read_outcome_rows(release,ids[calibration])[:,unique][:,axis_map(release_genes[unique],genes)]
    cal_units=np.unique(groups[calibration]);held_units=np.unique(groups[~calibration])
    outcomes=patient_means(cut,groups[calibration],cal_units)
    enough=np.isfinite(outcomes).sum(0)>=np.ceil(.8*len(cal_units))
    genes=genes[enough];outcomes=outcomes[:,enough]
    units=np.r_[cal_units,held_units]
    unit_tissues=[]
    for u in units:
        values=np.unique(tissue[groups==u])
        if len(values)!=1:raise ValueError('One calibration donor spans multiple tissues')
        unit_tissues.append(values[0])
    out.mkdir(exist_ok=True,parents=True)
    with np.load(studies/'2026-11-30-organoid-assay/queries.npz') as b:
        expr=b['expr'][axis_map(b['ids'],ids)]
    np.savez_compressed(out/'training.npz',genes=genes,units=units,tissue=np.asarray(unit_tissues),train_y=outcomes,
                        expression=patient_means(expr,groups,units),ids=ids,groups=groups,
                        cal_models=ids[calibration],held_models=ids[~calibration])
    prep=dict(release_sha256=receipt['sha256'],train_sha256=digest(out/'training.npz'),calibration_models=ids[calibration].tolist(),
              held_models=ids[~calibration].tolist(),calibration_units=cal_units.tolist(),held_units=held_units.tolist(),
              genes=len(genes),source_cutoff='80% observed calibration donors')
    if donor_map is not None:
        prep.update(donor_map_sha256=digest(donor_map),fold_policy='leave_one_donor_out',
                    changed_receiving_ids=current.index[current.ModelIDChanged & ~calibration].tolist())
    (out/'training.json').write_text(json.dumps(prep,indent=2)+'\n')


def center_slope(p, y, q, pseudocount):
    ok=np.isfinite(y)
    count=ok.sum(0)
    pmean=np.where(ok,p,0).sum(0)/count
    dy=y-np.nanmean(y,axis=0);dp=p-pmean
    cov=np.nansum(dp*dy,axis=0);var=np.where(ok,dp*dp,0).sum(0)
    shared=np.sum(cov)/max(np.sum(var),1e-10)
    lam=pseudocount*var/count
    slopes=np.clip(np.divide(cov+lam*shared,var+lam,out=np.zeros_like(var),where=var>1e-10),-3,3)
    predicted_level=np.nanmedian(y-dp*slopes,axis=0)
    return predicted_level+(q-pmean)*slopes


def stack_weights(forecasts, outcomes):
    valid=np.isfinite(outcomes).ravel()
    y=outcomes.ravel()[valid]
    matrix=np.ascontiguousarray(forecasts.reshape(len(forecasts),-1)[:,valid],dtype=float)
    errors=np.mean(abs(matrix-y),axis=1)
    start=np.zeros(len(errors));start[np.argmin(errors)]=1
    def objective(w):
        delta=w@matrix-y
        return np.mean(abs(delta)),matrix@np.sign(delta)/len(y)
    fit=minimize(objective,start,jac=True,method='SLSQP',bounds=[(0,1)]*len(start),
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                 options={'ftol':1e-8,'maxiter':120})
    w=np.maximum(fit.x,0);w=w/w.sum()
    return start if np.mean(abs(w@matrix-y))>errors.min()+1e-8 else w


def kernels(train, query):
    mu=train.mean(0);sd=train.std(0)
    ok=sd>.1
    x=np.clip((train[:,ok]-mu[ok])/sd[ok],-6,6)
    q=np.clip((query[:,ok]-mu[ok])/sd[ok],-6,6)
    gram=x@x.T/x.shape[1];cross=q@x.T/x.shape[1]
    cosine=cross/np.maximum(np.sqrt((q*q).mean(1)[:,None]*np.diag(gram)[None,:]),1e-8)
    return gram,cross,np.argsort(-cosine,axis=1)


def local_ridge(y,gram,cross,penalty):
    mean=np.nanmean(y,axis=0)
    residual=np.nan_to_num(y-mean)
    return mean+cross@np.linalg.solve(gram+penalty*np.eye(len(gram)),residual)


TRANSFER=['centered_patient_mix','broad_ridge_4.0','broad_neighbors','sanger_ridge_4.0',
          'half_uncentered','trplet','clean_trplet','sanger_svr']


def experts(expr,tissue,observed,raw,train,query):
    y=observed[train];n=len(query)
    gram,cross,near=kernels(expr[train],expr[query])
    mean=np.nanmean(y,axis=0);med=np.nanmedian(y,axis=0)
    p={'calibration_mean':np.repeat(mean[None],n,axis=0),'calibration_median':np.repeat(med[None],n,axis=0)}
    tissue_means={}
    for t in np.unique(tissue[train]):
        match=tissue[train]==t;local=y[match]
        tissue_means[t]=(np.nansum(local,axis=0)+5*mean)/(np.isfinite(local).sum(0)+5)
    p['calibration_tissue']=np.stack([tissue_means.get(t,mean) for t in tissue[query]])
    for penalty in (.25,1.,4.,16.):
        p['rna_ridge_'+str(penalty)]=local_ridge(y,gram,cross,penalty)
    filled=np.where(np.isfinite(y),y,mean)
    for k in (3,7,15):
        p['rna_neighbors_'+str(k)]=filled[near[:,:k]].mean(1)
    for label,values in raw.items():
        p['raw_'+label]=values[query]
        if label not in TRANSFER:continue
        a,q=values[train],values[query]
        p['offset_'+label]=q+np.nanmedian(y-a,axis=0)
        for strength in (2,10,40):
            p['affine'+str(strength)+'_'+label]=center_slope(a,y,q,strength)
        if label in ('centered_patient_mix','clean_trplet'):
            for strength in (1.,4.):
                p['residual_ridge_'+str(strength)+'_'+label]=q+local_ridge(y-a,gram,cross,strength)
    return {k:v.astype('f4') for k,v in p.items()}


def raw_forecasts(studies,index,genes,ids,groups,units,public):
    base=studies/'2026-12-05-organoid-genome-by-patient'
    receipt=json.loads((base/'seal.json').read_text())['files']
    with np.load(base/'axes.npz') as axes:
        ix=axis_map(axes['ids'],ids);jx=axis_map(axes['genes'],genes)
    out={}
    for file,h in receipt.items():
        if file=='axes.npz':continue
        if digest(base/file)!=h:raise ValueError('Changed project forecast '+file)
        with np.load(base/file) as b:
            out[Path(file).stem]=patient_means(b['fitness'][np.ix_(ix,jx)],groups,units)
    control=index/'control_433_gene_mean.npz'
    if digest(control)!=json.loads(control.with_suffix('.receipt.json').read_text())['sha256']:
        raise ValueError('Changed assay-matched conventional-cell reference')
    with np.load(control) as b:
        sym=b['symbol'];unique=~pd.Index(sym).duplicated(keep=False)
        mapped=b['mean'][unique][axis_map(sym[unique],genes)]
        if np.isfinite(mapped).all():out['control_433']=np.tile(mapped,(len(units),1))
    if public:
        trplet=studies/'2026-12-05-organoid-trplet'
        for label,folder,phase in [('trplet',trplet,'all'),('clean_trplet',trplet/'scrubbed','all'),
                                   ('sanger_svr',trplet,'equal_training')]:
            gg,_,ii,p=forecast_file(folder,phase)
            out[label]=patient_means(p[np.ix_(axis_map(ii,ids),axis_map(gg,genes))],groups,units)
    return out


def fit_ensemble(oof,query,truth,strata,eligible,use_strata=True,coefficient_floor=1e-6):
    a=np.stack([oof[k] for k in eligible])
    p=np.stack([query[k] for k in eligible])
    common=stack_weights(a,truth)
    forecast=np.empty((p.shape[1],p.shape[2]))
    coefficients={}
    for level in np.unique(strata):
        take=strata==level
        w=(common+stack_weights(a[:,:,take],truth[:,take]))/2 if use_strata else common
        forecast[:,take]=np.einsum('m,mig->ig',w,p[:,:,take])
        coefficients[str(level)]={k:float(v) for k,v in zip(eligible,w) if v>coefficient_floor}
    return forecast,coefficients


def registered_experts(names):
    allowed_raw={'raw_broad_ridge_4.0','raw_centered_patient_mix','raw_broad_neighbors'}
    selected=[]
    for name in names:
        original_trplet=name.endswith('_trplet') and not name.endswith('_clean_trplet')
        extra_baseline=name.startswith(('affine2_','affine40_')) or (name.startswith('raw_') and name not in allowed_raw)
        if not original_trplet and not extra_baseline:selected.append(name)
    return selected


def fit(studies,index,out,panel):
    spec=json.loads((out/'training.json').read_text())
    if digest(out/'training.npz')!=spec['train_sha256']:raise ValueError('Calibration inputs changed')
    with np.load(out/'training.npz') as b:
        genes,units,tissue,y,expr,ids,groups=[b[k] for k in ('genes','units','tissue','train_y','expression','ids','groups')]
    public=(panel=='published')
    if public:
        trplet=studies/'2026-12-05-organoid-trplet'
        gg,_,_,_=forecast_file(trplet,'all')
        take=np.isin(genes,gg);genes=genes[take];y=y[:,take]
    raw=raw_forecasts(studies,index,genes,ids,groups,units,public)
    # Strata use only pre-existing predictions from query RNA. Assay outcomes
    # do not contribute to stratum assignment.
    scale=raw['centered_patient_mix'].std(0)
    strata=np.searchsorted(np.quantile(scale,[.25,.5,.75]),scale)
    cal=np.arange(len(y));held=np.arange(len(y),len(units))
    donor_order=sorted(cal,key=lambda i:hashlib.sha256(('recipient-calibration-v1:'+units[i]).encode()).hexdigest())
    folds=len(cal) if spec.get('fold_policy')=='leave_one_donor_out' else 5
    fold=np.empty(len(y),int);fold[donor_order]=cal%folds
    oof={}
    for k in range(folds):
        val=cal[fold==k]
        prediction=experts(expr,tissue,y,raw,cal[fold!=k],val)
        for name,value in prediction.items():
            if name not in oof:oof[name]=np.empty(y.shape,dtype='f4')
            oof[name][val]=value
    frozen=experts(expr,tissue,y,raw,cal,held)
    loss={k:float(np.nanmean(abs(v-y))) for k,v in oof.items()}
    # Include individually calibrated strong methods. Raw priors without a
    # calibration fit are scored separately, as are all ridge strengths.
    main=registered_experts(oof)
    unrestricted=main+[k for k in ('raw_trplet','offset_trplet','affine10_trplet') if k in oof]
    new_rna=[k for k in main if k.startswith(('rna_','residual_ridge_'))]
    lab_only=[k for k in main if k.startswith(('calibration_','rna_'))]
    recipes=[('registered_ensemble',main,True),('global_ensemble',main,False),
             ('without_new_rna',[k for k in main if k not in new_rna],True),
             ('without_transferred_predictors',lab_only,True)]
    if public:recipes.append(('unrestricted_ensemble',unrestricted,True))
    weights={}
    for name,methods,by_stratum in recipes:
        frozen[name],weights[name]=fit_ensemble(oof,frozen,y,strata,methods,by_stratum)
    best=min((k for k in loss if k!='raw_control_433'),key=loss.get)
    frozen['selected_single']=frozen[best]
    destination=out/panel;destination.mkdir(exist_ok=True)
    for name,values in frozen.items():
        if not np.isfinite(values).all():raise ValueError('Nonfinite test forecasts '+name)
    path=destination/'forecast.npz'
    np.savez_compressed(path,methods=list(frozen),forecasts=np.stack(list(frozen.values())).astype('f4'),
                        units=units[held],genes=genes,tissue=tissue[held])
    record=dict(file=path.name,sha256=digest(path),training_sha256=spec['train_sha256'],genes=len(genes),
                methods=list(frozen),calibration_patients=len(y),held_groups=len(held),selected_single=best,
                calibration_fold_mae=loss,ensemble_weights=weights,stratum_counts=np.bincount(strata).tolist())
    (destination/'seal.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    prep=sub.add_parser('extract')
    for name in ['studies','source','index','output']:prep.add_argument(name,type=Path)
    prep.add_argument('--donor-map',type=Path)
    lock=sub.add_parser('fit')
    for name in ['studies','index','output']:lock.add_argument(name,type=Path)
    lock.add_argument('panel',choices=['published','all'])
    args=parser.parse_args()
    if args.operation=='extract':extract(args.studies,args.source,args.index,args.output,args.donor_map)
    else:fit(args.studies,args.index,args.output,args.panel)
