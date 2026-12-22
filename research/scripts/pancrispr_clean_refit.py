"""Refit landmark dependencies after removing an entire receiving-donor cohort from historical inputs."""
import argparse
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from organoid_assay_bridge import fit_bridge
from organoid_trplet_score import axis_map
from pancrispr_control_fit import control_folds,local_components
from pancrispr_independent import entrez,official_matrix
from pancrispr_independent_refit import hash_file
from pancrispr_landmark import authors_axis,component_forecasts,group_folds,convex_weights
from pancrispr_symmetric import P


def write_json(path,doc):path.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


def censored_csv(path,allowed_model_to_donor,genes):
    # Check the first field in the original byte stream before decoding the numeric
    # row. Values belonging to a reserved patient never enter the isolated snapshot.
    sums={};counts={};seen=set()
    with path.open('rb') as f:
        header=next(csv.reader([next(f).decode('utf-8-sig')]));mapping={entrez(k):i for i,k in enumerate(header[1:])}
        cols=np.array([mapping[g] for g in genes],int)
        for raw in f:
            model,_,encoded=raw.partition(b',');model=model.decode().strip('"')
            if model not in allowed_model_to_donor:continue
            if model in seen:raise ValueError('Duplicate historical model')
            seen.add(model);patient=allowed_model_to_donor[model];values=next(csv.reader([encoded.decode()]))
            x=np.array([values[k] if values[k] not in ('','NA') else 'nan' for k in cols],dtype='f4');use=np.isfinite(x)
            if patient not in sums:sums[patient]=np.zeros(len(genes),'f8');counts[patient]=np.zeros(len(genes),int)
            sums[patient][use]+=x[use];counts[patient]+=use
    units=sorted(sums);values=np.stack([np.divide(sums[k],counts[k],out=np.full(len(genes),np.nan),where=counts[k]>0) for k in units]).astype('f4')
    return np.array(units),values,sorted(seen)


def impute(train,query):
    center=np.nanmedian(train,axis=0)
    if not np.isfinite(center).all():raise ValueError('Unmeasured retained landmark')
    return np.where(np.isfinite(query),query,center).astype('f4')


def read_excluded(path):
    if path.suffix=='.csv':
        with path.open() as f:return sorted(set(row['PatientID'] for row in csv.DictReader(f)))
    if path.suffix=='.json':
        j=json.loads(path.read_text())
        if isinstance(j,dict):j=j['historical_excluded_patients']
        return sorted(set(j))
    return sorted(set(path.read_text().split()))


def prepare(root,study,excluded):
    a=study/'clean_refit';a.mkdir(exist_ok=True)
    if (a/'development_seal.json').exists():raise FileExistsError('Restricted development data already frozen')
    omitted=read_excluded(excluded);s=root/'source-archives';prior=root/'analyses'/P;source=s/P
    meta=json.loads((s/'2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json').read_text())
    with np.load(prior/'history.npz') as h:
        # Metadata only: no old pilot or target values, fits, weights or normalizers.
        lines=h['lines'];historical=h['patients'];pilot=h['pilot']
    with np.load(prior/'project_all.npz') as reg:
        genes=reg['genes'];symbols=reg['symbols']
    with np.load(study/'inputs.npz') as q:
        if set(q['patients'])-set(omitted):raise ValueError('Receiving donor missing from exclusion list')
        np.testing.assert_equal(q['pilot'],pilot);current=q['fitness'];qid=q['ids'];qpatient=q['patients'];qlibs=q['library']
        qtissue=q['tissues'];qprimary=q['primary'] if 'primary' in q.files else np.ones(len(qid),bool)
    lineage={mid:meta['OncotreeLineage'][mid] for mid in lines}
    allowed={mid:meta['PatientID'][mid] for mid in lines if meta['PatientID'][mid] not in omitted}
    if set(allowed.values())&set(omitted):raise ValueError('Excluded donor remains')
    declared=json.loads(excluded.read_text())
    if set(allowed.values())!=set(declared['training_patients']) or set(lines)-set(allowed)!=set(declared['historical_excluded_lines']) or set(allowed)&set(declared['excluded_models']):raise ValueError('Alias-expanded exclusion manifest disagrees')
    # Stable case order matches the prior source roster when a donor owns several lines.
    tissue={};
    for mid in lines:
        if mid in allowed:tissue.setdefault(allowed[mid],lineage[mid] or 'Unknown')
    shared=np.r_[pilot,genes];modern=s/'organoid-fitness-published/depmap24q4/CRISPRGeneEffect.csv'
    patients,all_y,modern_lines=censored_csv(modern,allowed,shared)
    if set(patients)!=set(allowed.values()) or set(modern_lines)!=set(allowed):raise ValueError('Restricted historical roster differs from raw source')
    cut=len(pilot);x=all_y[:,:cut];y=all_y[:,cut:]
    if set(qpatient)&set(patients):raise ValueError('Receiving donor in development data')
    ctrl=list(csv.DictReader((prior/'paired_controls_roster.csv').open()));cpatients=np.array([r['PatientID'] for r in ctrl]);cids=np.array([r['ScreenID'] for r in ctrl]);clibs=np.array([r['Library'] for r in ctrl])
    if set(cpatients)-set(patients) or set(cpatients)&set(omitted):raise ValueError('Registered control missing or reserved')
    noncontrol=~np.isin(patients,cpatients)
    authors,features=authors_axis(source,genes,symbols,pilot,True);np.testing.assert_equal(authors,np.arange(len(genes)))
    tc=root/'verification/2026-12-05-pancrispr-independent/refit_tree_counts.npz';settings=json.loads((tc.parent/'refit_archived_settings.json').read_text())
    if hash_file(tc)!=settings['tree_counts_sha256']:raise ValueError('Changed public per-gene tree counts')
    with np.load(tc) as trees:np.testing.assert_equal(trees['genes'],genes);counts=trees['n_estimators']
    cvalues=np.empty((len(cids),len(shared)),dtype='f4')
    for lib in sorted(set(clibs)):
        rows=clibs==lib;cvalues[rows]=official_matrix(source/('paired-controls-'+lib),cids[rows],shared)[0]
    cold=all_y[axis_map(patients,cpatients)]
    # Fit the CERES bridge on models present in both raw assay releases. Compute
    # modern and old donor averages from the very same models for each paired input.
    old=source/'19q4_Achilles_gene_effect.csv';oldp,oldx,common=censored_csv(old,allowed,pilot)
    newp,newx,confirmed=censored_csv(modern,{mid:allowed[mid] for mid in common},pilot);np.testing.assert_equal(newp,oldp)
    if set(common)!=set(confirmed):raise ValueError('CERES patient mismatch')
    good=np.isfinite(oldx).all(1)&np.isfinite(newx).all(1);bridge={}
    for tag,use in [('full',good),('control',good&~np.isin(newp,cpatients))]:
        for key,val in fit_bridge(newx[use],oldx[use]).items():bridge[tag+'_'+key]=val
        bridge[tag+'_patients']=newp[use]
    np.savez_compressed(a/'native_bridges.npz',**bridge)
    numeric=a/'development.npz'
    np.savez_compressed(numeric,genes=genes,symbols=symbols,pilot=pilot,features=features,trees=counts,patients=patients,x=x,y=y,tissues=[tissue[k] for k in patients],cids=cids,cpatients=cpatients,clibs=clibs,cvalues=cvalues,cold=cold,
                        noncontrol=noncontrol,omitted=omitted,qids=qid,qpatients=qpatient,qtissues=qtissue,qprimary=qprimary,qlibs=qlibs,qraw=current,coverage=np.isfinite(y).mean(0))
    write_json(a/'development_seal.json',dict(utc=datetime.now(timezone.utc).isoformat(),excluded_source_sha256=hash_file(excluded),omitted=list(omitted),original_historical=len(historical),retained=len(patients),
               raw_lines_read=len(modern_lines),reference_donors=len(set(cpatients)),nonreference=int(noncontrol.sum()),test_donors=len(qid),no_test_patients=True,eligible_historical_targets=int((np.isfinite(y).mean(0)>=.95).sum()),
               bridge_models=len(common),bridge_complete_full=int(good.sum()),bridge_complete_without_controls=int((good&~np.isin(newp,cpatients)).sum()),development_sha256=hash_file(numeric),input_sha256=hash_file(study/'inputs.npz'),bridge_sha256=hash_file(a/'native_bridges.npz')))
    print('Restricted historic',len(patients),'clinical controls',len(set(cpatients)),'test donors',len(qid),flush=True)


def controls(u,a):
    c=u['cvalues'];old=u['cold'];pilot=u['pilot'];k=len(pilot);x=u['x'];y=u['y'];noncontrol=u['noncontrol'];clibs=u['clibs']
    fold,votes=control_folds(u['cpatients']);default=np.nanmedian(np.c_[x[noncontrol],y[noncontrol]],axis=0)
    for is_new in (False,True):
        raw=u['qraw'] if is_new else c[:,:k];available=np.isfinite(raw);q=impute(x if is_new else x[noncontrol],raw)
        libraries=u['qlibs'] if is_new else clibs;ids=u['qids'] if is_new else u['cids']
        adjusted=q.copy();shift=np.empty((len(q),y.shape[1]),dtype='f4');local={};covers={}
        for lib in sorted(set(libraries)):
            for f in ([-1] if is_new else np.unique(fold)):
                ix=libraries==lib
                if not is_new:ix &= fold==f
                if not ix.any():continue
                train=(clibs==lib)&(fold!=f)
                if not is_new and set(u['cpatients'][train])&set(u['cpatients'][ix]):raise ValueError('Donor leaked across calibration folds')
                bank,adjusted[ix],shift[ix]=local_components(c[train],old[train],q[ix],available[ix],k,default)
                if is_new:covers[lib]=np.isfinite(c[train,k:]-old[train,k:]).sum(0)*2>=train.sum()
                for n,val in bank.items():local.setdefault(n,np.empty_like(shift))[ix]=val
        tag='query' if is_new else 'control';coh=np.ones(len(x),bool) if is_new else noncontrol
        np.savez_compressed(a/(tag+'_calibration.npz'),ids=ids,raw=q,adjusted=adjusted,shift=shift,observed=available,local_names=list(local),local=np.stack(list(local.values())),
                coverage=np.logical_and.reduce(list(covers.values())) if covers else np.ones(y.shape[1],bool),folds=fold,votes=votes)
        np.savez_compressed(a/(tag+'_rf_job.npz'),genes=u['genes'],features=u['features'],tree_counts=u['trees'],train=impute(x[coh],x[coh]),y=y[coh],
                            query=np.r_[q,adjusted],ids=np.tile(ids,2),variants=np.repeat(['raw','paired'],len(ids)))


def phase_inputs(root,study,exclusions):
    prepare(root,study,exclusions);a=study/'clean_refit'
    with np.load(a/'development.npz') as z:controls({k:z[k] for k in z.files},a)


def learn_mix(x,y,tissues,features):
    folds=group_folds(tissues);rng=np.random.default_rng(193188);r,c=np.unravel_index(rng.choice(y.size,min(1400000,y.size),replace=False),y.shape)
    keep=np.isfinite(y[r,c]);r,c=r[keep],c[keep];oof=None
    for fold in np.unique(folds):
        take=folds==fold;train=~take;bank=component_forecasts(impute(x[train],x[train]),y[train],impute(x[train],x[take]),features);names=[n for n in bank if n!='published_features_ridge']
        if oof is None:oof=np.empty((len(r),len(names)),dtype='f4')
        pts=np.flatnonzero(take[r]);predrows=np.searchsorted(np.flatnonzero(take),r[pts])
        for i,n in enumerate(names):oof[pts,i]=bank[n][predrows,c[pts]]
    spread=np.nanstd(y,axis=0);bins=np.searchsorted(np.quantile(spread,[.25,.5,.75]),spread);global_w=convex_weights(oof,y[r,c]);weights=[]
    for b in range(4):
        select=bins[c]==b;weights.append(.75*convex_weights(oof[select],y[r[select],c[select]])+.25*global_w)
    return names,bins,np.stack(weights),global_w


def historical(study,tag):
    a=study/'clean_refit';fresh=tag=='query'
    with np.load(a/'development.npz') as u,np.load(a/(tag+'_calibration.npz')) as q:
        use=np.ones(len(u['x']),bool) if fresh else u['noncontrol'];x=u['x'][use];y=u['y'][use];f=u['features'];t=u['tissues'][use]
        names,bins,weights,global_w=learn_mix(x,y,t,f)
        for suffix,query in [('raw',q['raw']),('adjusted',q['adjusted'])]:
            bank=component_forecasts(impute(x,x),y,query,f);src=np.stack([bank[n] for n in names])
            bank['project']=np.einsum('gm,mig->ig',weights[bins],src).astype('f4');bank['global']=np.einsum('m,mig->ig',global_w,src).astype('f4');bank['equal']=src.mean(0)
            np.savez_compressed(a/(tag+'_'+suffix+'_historical.npz'),names=list(bank),forecasts=np.stack(list(bank.values())).astype('f4'),bins=bins,weights=weights,global_weights=global_w,components=names)
    print(tag,'historical frozen',len(x),len(bins),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','control_history','query_history']);p.add_argument('root',type=Path);p.add_argument('study',type=Path);p.add_argument('--exclusions',type=Path);args=p.parse_args()
    with threadpool_limits(3):
        if args.stage=='prepare':phase_inputs(args.root,args.study,args.exclusions)
        else:historical(args.study,args.stage.split('_')[0])
