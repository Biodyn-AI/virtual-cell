"""Learn equal-budget calibration from development donors assayed in both releases."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL,download
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_landmark import component_forecasts,convex_weights,group_folds
from pancrispr_landmark_data import STUDY
from pancrispr_matched_library import SECOND,matched_delta,shift_input


def control_folds(patients):
    unique,idx,counts=np.unique(patients,return_inverse=True,return_counts=True)
    order=sorted(range(len(unique)),key=lambda i:hashlib.sha256(('pancrispr-control-calibration/'+unique[i]).encode()).digest())
    fold=np.empty(len(unique),int)
    fold[order]=np.arange(len(order))%5
    return fold[idx],1/counts[idx]


def fit_weights(predictions,observed,row,col,bins):
    usable=np.isfinite(observed[row,col])
    design=predictions[usable]
    actual=observed[row[usable],col[usable]]
    global_weights=convex_weights(design,actual)
    by_bin=[]
    for group in range(4):
        subset=bins[col[usable]]==group
        by_bin.append(.75*convex_weights(design[subset],actual[subset])+.25*global_weights)
    return np.array(by_bin),global_weights


def honest_historical(x,y,tissues,features):
    folds=group_folds(tissues)
    rng=np.random.default_rng(193188)
    row,col=np.unravel_index(rng.choice(y.size,min(1400000,y.size),replace=False),y.shape)
    sampled=None
    for fold in np.unique(folds):
        held=np.flatnonzero(folds==fold);use=folds!=fold
        bank=component_forecasts(x[use],y[use],x[held],features)
        names=[n for n in bank if n!='published_features_ridge']
        if sampled is None:sampled=np.empty((len(row),len(names)),dtype='f4')
        take=np.flatnonzero(folds[row]==fold)
        for i,name in enumerate(names):
            sampled[take,i]=bank[name][np.searchsorted(held,row[take]),col[take]]
    spread=np.nanstd(y,axis=0)
    bins=np.searchsorted(np.quantile(spread,[.25,.5,.75]),spread)
    weights,_=fit_weights(sampled,y,row,col,bins)
    return names,weights[bins]


def local_components(v,old,query,mask,pilot_count,default):
    """Estimate all corrections from the other patients of the same receiving library."""
    shift,coverage=matched_delta(old,v)
    adjusted=shift_input(query,mask,shift[:pilot_count])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median=np.nanmedian(v[:,pilot_count:],axis=0)
        pilot_median=np.nanmedian(v[:,:pilot_count],axis=0)
    center=np.where(np.isfinite(median),median,default[pilot_count:])
    pilot_median=np.where(np.isfinite(pilot_median),pilot_median,default[:pilot_count])
    x=np.where(np.isfinite(v[:,:pilot_count]),v[:,:pilot_count],pilot_median)
    y=np.where(np.isfinite(v[:,pilot_count:]),v[:,pilot_count:],center)
    scale=np.maximum(x.std(0),.035);z=np.clip((x-x.mean(0))/scale,-6,6)
    q=np.clip((query-x.mean(0))/scale,-6,6);kernel=z@z.T/pilot_count
    bank={'local_median':np.broadcast_to(center,(len(q),len(center))),
          'local_mean':np.broadcast_to(y.mean(0),(len(q),len(center)))}
    for reg in (.25,4.,16.):
        bank['local_ridge_'+str(reg)]=y.mean(0)+(q@z.T/pilot_count)@np.linalg.solve(kernel+reg*np.eye(len(x)),y-y.mean(0))
    return bank,adjusted,shift[pilot_count:]


def assemble_components(raw,adjusted,shift,local,project_weights):
    names,weights=project_weights
    def reduced(bank):
        project=np.einsum('gm,mig->ig',weights,np.stack([bank[n] for n in names]),optimize=True)
        return {'source_project':project,'source_ridge100':bank['ridge_100'],'source_pc8':bank['pc8'],'source_median':bank['median']}
    original=reduced(raw);corrected=reduced(adjusted)
    output=dict(local)
    for name,p in original.items():
        output[name]=p
        output[name+'_output_shift']=p+shift
        output[name+'_both_shifts']=corrected[name]+shift
    return output


def fit(root):
    study=root/'analyses'/STUDY
    final=study/'control_fit_equal_votes_seal.json'
    if final.exists():raise FileExistsError('Control calibration already frozen')
    controls=pd.read_csv(study/'paired_controls_roster.csv')
    if digest(study/'paired_controls_roster.csv')!=json.loads((study/'paired_controls_roster.json').read_text())['roster_sha256']:
        raise ValueError('Historical reference roster changed')
    with np.load(study/'history.npz') as h,np.load(study/'inputs.npz') as inp,np.load(study/'project_all.npz') as model:
        genes=model['genes'];features=model['features'];pilot=h['pilot'];hist_ids=h['patients'];tissues=h['tissues']
        x=inp['train_pilot'];y=h['train_y'][:,axis_map(h['targets'],genes)]
        full_mix=(model['components'],model['weights'][model['bins']])
        qt_bins=model['bins']
        hist=np.column_stack([h['train_pilot'],y])
    query_ids=[];query_lib=[];query_x=[];query_available=[]
    for cohort in (STUDY,SECOND):
        folder=root/'analyses'/cohort
        roster=pd.read_csv(folder/'roster.csv').set_index('ScreenID')
        with np.load(folder/'inputs.npz') as b:
            query_ids.extend(b['ids']);query_lib.extend(roster.loc[b['ids']].Library)
            query_x.extend(b['test_pilot']);query_available.extend(b['measured_pilot'])
    query_x=np.asarray(query_x);query_available=np.asarray(query_available);query_lib=np.array(query_lib)
    gene_spec=[{'id':k} for k in np.r_[pilot,genes]]
    current=np.full((len(controls),len(gene_spec)),np.nan,dtype='f4')
    for lib in sorted(set(controls.Library)):
        pick=controls.Library==lib
        folder=root/'source-archives'/STUDY/('paired-controls-'+lib)
        current[pick]=download(folder,controls.ScreenID[pick].tolist(),gene_spec,MATRIX_URL)
    old=hist[axis_map(hist_ids,controls.PatientID)]
    keep=~np.isin(hist_ids,controls.PatientID)
    print('Fitting source excluding',np.sum(~keep),'control patients',flush=True)
    historical_mix=honest_historical(x[keep],y[keep],tissues[keep],features)
    default=np.nanmedian(hist[keep],axis=0)
    folds,votes=control_folds(controls.PatientID.to_numpy(str))
    observed=np.isfinite(current[:,:len(pilot)])
    train_query=np.where(observed,current[:,:len(pilot)],default[:len(pilot)])
    all_banks=[]
    for is_new in (False,True):
        q=query_x if is_new else train_query
        available=query_available if is_new else observed
        libs=query_lib if is_new else controls.Library.to_numpy()
        shifts=np.zeros((len(q),len(genes)),dtype='f4');translated=q.copy();local={}
        for lib in sorted(set(libs)):
            for fold in ([-1] if is_new else np.unique(folds)):
                group=libs==lib
                if not is_new:group &= folds==fold
                if not np.any(group):continue
                training=(controls.Library==lib).to_numpy()&(folds!=fold)
                lb,translated[group],shifts[group]=local_components(current[training],old[training],q[group],available[group],len(pilot),default)
                for name,p in lb.items():
                    local.setdefault(name,np.empty((len(q),len(genes)),dtype='f4'))[group]=p
        hx=x if is_new else x[keep];hy=y if is_new else y[keep]
        raw=component_forecasts(hx,hy,q,features)
        shifted=component_forecasts(hx,hy,translated,features)
        bank=assemble_components(raw,shifted,shifts,local,full_mix if is_new else historical_mix)
        all_banks.append(bank)
    control,held=all_banks
    names=list(control)
    if list(held)!=names:raise ValueError('Control and held methods differ')
    # Sample the same number of finite control measurements for each unique
    # patient within each variability bin. The donor screened twice splits its vote.
    rng=np.random.default_rng(703927)
    rows=[];cols=[]
    for group in range(4):
        available=np.isfinite(current[:,len(pilot):])&(qt_bins==group)
        budget=min(1800,2*int(np.min(available.sum(1)/votes)//2))
        if budget<100:raise ValueError('Insufficient control measurements per bin')
        for i,vote in enumerate(votes):
            selected=rng.choice(np.flatnonzero(available[i]),int(budget*vote),replace=False)
            rows.extend([i]*len(selected));cols.extend(selected)
    row=np.array(rows);col=np.array(cols)
    sample=np.column_stack([control[n][row,col] for n in names])
    weights,global_weights=fit_weights(sample,current[:,len(pilot):],row,col,qt_bins)
    pred=np.stack([held[n] for n in names]).astype('f4')
    candidates={'control_fitted':np.einsum('gm,mig->ig',weights[qt_bins],pred),
                'control_pooled':np.einsum('m,mig->ig',global_weights,pred),'control_equal':pred.mean(0),'control_local_mean':held['local_mean']}
    dest=study/'control_fit_equal_votes.npz'
    np.savez_compressed(dest,genes=genes,ids=np.array(query_ids),methods=list(candidates),
                        predictions=np.stack(list(candidates.values())).astype('f4'),weights=weights,
                        pooled=global_weights,components=names,patients=controls.PatientID.to_numpy(str),folds=folds)
    final.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=digest(dest),
                    references=int(len(set(controls.PatientID))),historical_omitting_reference=int(keep.sum()),
                    methods=list(candidates),receiving_screens=len(query_ids)),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    with threadpool_limits(3):fit(parser.parse_args().root)
