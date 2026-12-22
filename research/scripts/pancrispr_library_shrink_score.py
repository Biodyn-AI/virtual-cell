"""Audit measurement differences and patient-level MAE in the three examined cohorts."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_library_shrink import METHODS
from pancrispr_library_shrink_data import P,S,A,STUDY,RESERVE


def summaries(matrix):
    rows=np.asarray(matrix)
    finite=np.isfinite(rows)
    per_row={
        'profile_mean':np.nanmean(rows,axis=1),
        'profile_sd':np.nanstd(rows,axis=1),
        'depleted_fraction':((rows<-.5)&finite).sum(1)/finite.sum(1),
    }
    return {name:float(values.mean()) for name,values in per_row.items()}


def bootstrap(losses,target,rivals,indices,weights):
    """Reselect the lowest-error competitor within each paired patient resample."""
    target_loss=losses[target,indices]
    candidates=losses[np.ix_(rivals,indices)]
    best=int(np.argmin(candidates.mean(1)))
    delta=(candidates@weights.T).min(0)-target_loss@weights.T
    return dict(best_index=int(rivals[best]),best_mae=float(candidates[best].mean()),
                reduction=float((candidates[best]-target_loss).mean()),
                ci95=np.quantile(delta,[.025,.975]).tolist(),
                donor_wins=int((target_loss<candidates[best]).sum()))


def score(root):
    studies=root/'analyses'
    folder=studies/STUDY
    fp=folder/'library_shrink_forecasts.npz'
    seal=json.loads((folder/'library_shrink_seal.json').read_text())
    if digest(fp)!=seal['forecast_sha256']:
        raise ValueError('Frozen forecast changed')
    with np.load(folder/'development.npz') as d,np.load(fp) as f:
        ids=d['qids'];cohort=d['cohort'];libs=d['qlibs'];tissues=d['qtissues']
        patients=d['qpatients'];control_patients=d['cpatients'];clibs=d['clibs']
        own=f['forecasts'];fg=f['genes'];pilot=d['qraw'];count=pilot.shape[1]
        cy=d['cvalues'][:,count:];old=d['cold'][:,count:]
        np.testing.assert_array_equal(ids,f['ids'])
        np.testing.assert_array_equal(f['methods'],METHODS)
    if len(set(patients))!=len(patients):
        raise ValueError('Bootstrap unit is not a unique patient')
    historical={}
    outcome={}
    observed=[]
    parts=[]
    panels=[]
    sources={}
    for label,study in [('first',P),('second',S),('reserve',RESERVE)]:
        path=studies/study
        ref=path/'reserve_forecasts.npz' if label=='reserve' else studies/A/'portable_verification_complete.npz'
        if ref not in historical:
            with np.load(ref) as f:
                names=f['methods'].tolist();keep=[i for i,n in enumerate(names) if not n.startswith('symmetric_replayed_project')]
                historical[ref]=(f['ids'],f['genes'],[names[i] for i in keep],f['forecasts'][keep])
        previous_ids,prevgenes,names,bank=historical[ref]
        use=np.flatnonzero(cohort==label);held=path/'held.npz'
        checksum=digest(held)
        if checksum!=json.loads((path/'held_receipt.json').read_text())['sha256']:
            raise ValueError('Receiving observations changed')
        sources[label]={'held':checksum,'forecasts':digest(ref)}
        with np.load(held) as m:
            genes=m['genes']
            measured=m['observed'][axis_map(m['ids'],ids[use])]
        panels.append(genes);observed.extend(measured)
        source_rows=axis_map(previous_ids,ids[use]);source_columns=axis_map(prevgenes,genes)
        historic=bank[:,source_rows][:,:,source_columns]
        ours=own[:,use][:,:,axis_map(fg,genes)]
        if not (np.isfinite(ours).all() and np.isfinite(historic).all()):
            raise ValueError('Nonfinite numerical comparison')
        forecast=np.concatenate([ours,historic],axis=0)
        err=np.empty((len(forecast),len(use)))
        for j,est in enumerate(forecast):
            err[j]=np.nanmean(np.abs(est-measured),axis=1)
        if parts and labels!=[*METHODS,*names]:
            raise ValueError('Comparator ordering changed')
        labels=[*METHODS,*names]
        parts.append(err)
    for genes in panels[1:]:
        np.testing.assert_array_equal(genes,panels[0])
    losses=np.concatenate(parts,axis=1)
    measured=np.asarray(observed);cols=axis_map(fg,panels[0])
    groups={'all':np.arange(len(ids))}
    for group in np.unique(cohort):
        groups[str(group)]=np.flatnonzero(cohort==group)
    for lib in np.unique(libs):
        groups[str(lib)]=np.flatnonzero(libs==lib)
        for group in np.unique(cohort):
            groups[str(group)+'/'+str(lib)]=np.flatnonzero((cohort==group)&(libs==lib))
    groups_by_lib={}
    for name,rows in groups.items():
        draws=np.random.default_rng(433109).multinomial(len(rows),np.ones(len(rows))/len(rows),size=10000)/len(rows)
        old_rivals=list(range(len(METHODS),len(labels)))
        pool={'all_previous':old_rivals,'all_other':[i for i in range(1,len(labels))]}
        for key in ['library_weights_shared','library_weights_half','control_fitted','symmetric_unrestricted_fitted','project__both_shifts','global__both_shifts']:
            pool[key]=[labels.index(key)]
        comparisons={}
        for key,rivals in pool.items():
            value=bootstrap(losses,0,rivals,rows,draws)
            value['best']=labels[value.pop('best_index')];comparisons[key]=value
        means=losses[:,rows].mean(1)
        groups_by_lib[name]=dict(donors=len(rows),gene_effects=summaries(measured[rows]),pilot_effects=summaries(pilot[rows]),
                                 tissue_counts={str(k):int((tissues[rows]==k).sum()) for k in np.unique(tissues[rows])},
                                 selected_mae=float(means[0]),rank=1+int((means<means[0]-1e-12).sum()),
                                 tied_including_selected=int(np.isclose(means,means[0],rtol=0.,atol=1e-12).sum()),
                                 comparisons=comparisons)
    shifts={}
    for lib in sorted(set(clibs)):
        rows=np.flatnonzero(clibs==lib)
        new,prev=cy[np.ix_(rows,cols)],old[np.ix_(rows,cols)]
        dif=new-prev
        shifts[lib]=np.nanmedian(dif,axis=0)
        outcome[str(lib)]=dict(assays=len(rows),patients=len(set(control_patients[rows])),current=summaries(new),previous=summaries(prev),
                median_per_gene_shift=float(np.median(shifts[lib])),
                median_absolute_per_gene_shift=float(np.median(np.abs(shifts[lib]))),
                fraction_positive_gene_shift=float((shifts[lib]>0).mean()),
                mean_paired_absolute_change=float(np.nanmean(np.abs(dif),axis=1).mean()))
    left,right=sorted(shifts)
    # Compare method preferences in tissue groups represented by both libraries.
    # This descriptive standardization removes differences in coarse tissue mix.
    preference=losses[labels.index('project__both_shifts')]-losses[labels.index('symmetric_unrestricted_fitted')]
    shared_tissues=sorted(set(tissues[libs==left])&set(tissues[libs==right]))
    tissue_results={}
    resamples=np.random.default_rng(433110)
    tissue_differences=[]
    for tissue in shared_tissues:
        means={}
        draws={}
        for lib in (left,right):
            values=preference[(libs==lib)&(tissues==tissue)]
            means[lib]={'patients':len(values),'shifted_minus_symmetric_mae':float(values.mean())}
            draws[lib]=resamples.choice(values,(10000,len(values))).mean(1)
        tissue_results[tissue]=means
        tissue_differences.append(draws[right]-draws[left])
    equal_tissue_difference=np.mean([v[right]['shifted_minus_symmetric_mae']-v[left]['shifted_minus_symmetric_mae'] for v in tissue_results.values()])
    tissue_adjusted={'tissues':tissue_results,'direction':right+' minus '+left,'mean_difference':float(equal_tissue_difference),
                     'ci95_donors_within_tissues':np.quantile(np.mean(tissue_differences,axis=0),[.025,.975]).tolist()}
    shared=np.intersect1d(control_patients[clibs==left],control_patients[clibs==right])
    paired={}
    for patient in shared:
        a=cy[(clibs==left)&(control_patients==patient),:][:,cols]
        b=cy[(clibs==right)&(control_patients==patient),:][:,cols]
        paired[str(patient)]={'signed_mean_'+left+'_minus_'+right:float(np.nanmean(a-b)),'mae':float(np.nanmean(np.abs(a-b)))}
    o=np.array(seal['shared_half_separate_oof']);nested=np.array(seal['outer_nested_errors']);vote=np.array(seal['votes'])
    oof={}
    for lib in np.unique(clibs):
        rows=clibs==lib
        oof[str(lib)]=dict(shared_half_separate=np.average(o[rows],weights=vote[rows],axis=0).tolist(),
                       nested=float(np.average(nested[rows],weights=vote[rows])),alpha=seal['selected'][str(lib)])
    data=dict(genes=len(panels[0]),methods=labels,ids=ids.tolist(),patients=patients.tolist(),library=libs.tolist(),tissues=tissues.tolist(),
              cohort=cohort.tolist(),donor_mae=losses.tolist(),groups=groups_by_lib,reference_patients=outcome,
              calibration_oof=oof,pairwise_gene_shift_correlation=float(np.corrcoef(shifts[left],shifts[right])[0,1]),
              shared_control_patients=paired,tissue_standardization=tissue_adjusted,sources=sources,numerical_sha256=seal['forecast_sha256'])
    (folder/'library_shrink_scores.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for name in ['all',*np.unique(libs),*np.unique(cohort)]:
        g=groups_by_lib[name]
        print(name,g['donors'],g['selected_mae'],g['rank'],g['comparisons']['all_previous'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    with threadpool_limits(3):
        score(parser.parse_args().root)
