"""Transfer the frozen Broad adaptation to the historical Sanger patient holdout."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_recipient_calibration_score import summarize
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_cell_fitness import organoid
from predict_organoid_recipient_calibration import components,predict


def eligible(root,ids,patients,held,folder):
    passport=pd.read_csv(root/'analyses/2026-11-30-fitness-transfer/models.csv').set_index('model_id').loc[ids]
    metadata=root/'source-archives/2026-12-05-broad-organoid-cohort-metadata'
    current=json.loads((metadata/'depmap_model_metadata.json').read_text())['PatientID']
    links=pd.read_csv(metadata/'sanger_passport_to_current_broad_patient.csv',keep_default_na=False)
    linked=links[links.PatientID!='']
    with np.load(root/'analyses/2026-11-30-organoid-assay/priors.npz') as priors:
        source={current[m] for m in priors['line_ids']}
        if set(priors['org_patients'])&set(patients[held]):
            raise ValueError('Historical Sanger source overlaps its own holdout')
    spec=json.loads((folder/'training.json').read_text())
    source.update(spec['calibration_units'])
    excluded=set(linked.loc[linked.PatientID.isin(source),'SangerPatientID'])
    with zipfile.ZipFile(root/'source-archives/organoid-fitness-published/validation.zip') as archive:
        def table(suffix):
            return pd.read_csv(archive.open(next(n for n in archive.namelist() if n.endswith(suffix))))
        ex=table('sanger_independent_cohort_excluded_14.csv')
        reg=table('sanger_model_registry_148.csv')
    relatives=reg[reg.PatientID.isin(ex.individual_ID)]
    identifiers=set(ex.sanger_ID)|set(ex.sample_ID)|set(relatives.SangerID)|set(relatives.ModelID)
    excluded.update(patients[passport.model_name.isin(identifiers)|passport.HCMI.isin(identifiers)])
    keep=~np.isin(patients,list(excluded))
    test=keep & held
    info=dict(original_held_donors=len(set(patients[held])),eligible_held_donors=len(set(patients[test])),
              eligible_held_organoids=int(test.sum()),excluded_held_donors=sorted(set(patients[held])-set(patients[test])),
              eligible_held_with_current_broad_link=len(set(patients[test])&set(linked.SangerPatientID)),
              eligible_development_donors=len(set(patients[keep & ~held])))
    return keep,info


def freeze(root,folder,strong=False):
    studies=root/'analyses';native=studies/'2026-11-30-organoid-fitness'
    with np.load(native/'org_inputs.npz') as b:
        x,t,held,ids,donors,axis,y=(b[k] for k in ('expr','tissue','held','ids','patient','genes','y'))
    keep,report=eligible(root,ids,donors,held,folder)
    develop=~held & keep;test=held & keep
    q=dict(tpm=np.exp2(x[keep].astype(float))-1,genes=axis,tissues=t[keep],ids=ids[keep])
    if strong:
        genes,experts,names,weights,bins,_=components(studies,folder,q)
        raw=np.einsum('gm,mig->ig',weights[bins],np.stack([experts[n] for n in names])).astype('f4')
    else:
        genes,raw=predict(studies,folder,q)
    with np.load(native/'org_rna.npz') as b:
        if not np.array_equal(b['patients'],donors[held]):
            raise ValueError('Unexpected donor order in original Sanger forecasts')
        banks={m:p[np.ix_(keep[held],axis_map(b['genes'],genes))] for m,p in zip(b['methods'],b['predictions'])}
    d=donors[develop];u=np.unique(d)
    source_center=patient_means(raw[~held[keep]],d,u).mean(0)
    local_center=np.nanmedian(patient_means(y[keep[~held]][:,axis_map(axis,genes)],d,u),axis=0)
    raw_test=raw[held[keep]]
    banks['broad_registered']=raw_test
    with np.load(folder/'portable_anchor.npz') as b:
        if not np.array_equal(b['genes'],genes):raise ValueError('Changing gene order in anchored fit')
        for kind in ['433','local']:
            banks['broad_anchored_'+kind]=b['anchor_'+kind]+b['weight_'+kind]*(raw_test-b['center'])
        # The static Broad per-gene level cancels under assay-specific centering.
        shifted=local_center+b['weight_433']*(raw_test-source_center)
    banks['broad_recentered_on_sanger']=shifted
    banks['equal_weight_return']=.5*(shifted+banks['variance_adaptive_stack'])
    if strong:
        prior=folder/'sanger_return_forecast.npz'
        original=json.loads((folder/'sanger_return_seal.json').read_text())
        if digest(prior)!=original['forecast_sha256']:raise ValueError('Original return freeze changed')
        with np.load(prior) as b:
            np.testing.assert_array_equal(b['values'][list(b['methods']).index('equal_weight_return')],
                                          banks['equal_weight_return'].astype('f4'))
        # Compare equally weighted blends for every portable expert, alongside the registered
        # model's two ablations with their original Broad-only mixture coefficients.
        spec=json.loads((folder/'all/seal.json').read_text())
        for ablation in ['without_new_rna','without_transferred_predictors','global_ensemble']:
            w=spec['ensemble_weights'][ablation]
            selected=sorted({n for d_ in w.values() for n in d_})
            coeff=np.array([[w[str(k)].get(n,0.) for n in selected] for k in range(4)])
            experts[ablation]=np.einsum('gm,mig->ig',coeff[bins],np.stack([experts[n] for n in selected]))
        for name,value in experts.items():
            ctr=patient_means(value[~held[keep]],d,u).mean(0)
            banks['equal_'+name]=.5*(banks['variance_adaptive_stack']+local_center+value[held[keep]]-ctr)
        with np.load(folder/'portable_anchor.npz') as anchor:
            weight=float(anchor['weight_433'])
        historical_center=patient_means(experts['raw_centered_patient_mix'][~held[keep]],d,u).mean(0)
        portable=folder/'sanger_return_parameters.npz'
        np.savez_compressed(portable,genes=genes,native_center=local_center,source_center=source_center,weight=weight,
                            historical_center=historical_center)
        (folder/'sanger_return_parameters.json').write_text(json.dumps(dict(sha256=digest(portable),
             native_fit_sha256=digest(native/'org_rna_fit.json'),native_input_sha256=digest(native/'org_inputs.npz')),indent=2)+'\n')
    stem='sanger_return_components' if strong else 'sanger_return'
    dest=folder/(stem+'_forecast.npz')
    np.savez_compressed(dest,genes=genes,patients=donors[test],tissue=t[test],ids=ids[test],
                        values=np.stack(list(banks.values())).astype('f4'),methods=list(banks))
    report.update(forecast_sha256=digest(dest),genes=len(genes),source_model_sha256=digest(folder/'portable_model.npz'),
                  source_anchor_sha256=digest(folder/'portable_anchor.npz'),native_forecast_sha256=digest(native/'org_rna.npz'))
    (folder/(stem+'_seal.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def score(root,folder,strong=False):
    stem='sanger_return_components' if strong else 'sanger_return'
    native=root/'analyses/2026-11-30-organoid-fitness'
    path=folder/(stem+'_forecast.npz')
    seal=json.loads((folder/(stem+'_seal.json')).read_text())
    if digest(path)!=seal['forecast_sha256'] or digest(native/'org_rna.npz')!=seal['native_forecast_sha256']:
        raise ValueError('Historical or transferred forecast differs from seal')
    with np.load(path) as b:
        ids,donors,t,genes,names,values=(b[k] for k in ('ids','patients','tissue','genes','methods','values'))
    with np.load(native/'org_inputs.npz') as b:all_ids=b['ids'][b['held']]
    with np.load(native/'org_rna.npz') as b:all_genes=b['genes']
    truth=np.load(native/'org_truth.npy')[np.ix_(axis_map(all_ids,ids),axis_map(all_genes,genes))]
    units=np.unique(donors)
    labels=[]
    for p in units:
        tissue=np.unique(t[donors==p])
        if len(tissue)!=1:raise ValueError('One patient has multiple tissue labels')
        labels.append(tissue[0])
    y=patient_means(truth,donors,units)
    v=np.stack([patient_means(p,donors,units) for p in values])
    # The common scorer names the study's static median explicitly.
    names=np.array(['calibration_median' if n=='median' else n for n in names])
    report=summarize(y,names,v,np.array(labels),'variance_adaptive_stack',candidate='equal_weight_return')
    (folder/(stem+'_scores.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def predict_return(root,folder,query,method='registered'):
    native=root/'analyses/2026-11-30-organoid-fitness'
    parameters=folder/'sanger_return_parameters.npz'
    receipt=json.loads((folder/'sanger_return_parameters.json').read_text())
    for name,path in [('sha256',parameters),('native_fit_sha256',native/'org_rna_fit.json'),
                      ('native_input_sha256',native/'org_inputs.npz')]:
        if digest(path)!=receipt[name]:raise ValueError('Changed Sanger return parameter '+path.name)
    if method=='precalibration':
        genes,bank,*_=components(root/'analyses',folder,query)
        raw=bank['raw_centered_patient_mix']
    else:genes,raw=predict(root/'analyses',folder,query)
    native_genes,local=organoid(native,query,False,'registered')
    with np.load(parameters) as b:
        np.testing.assert_array_equal(b['genes'],genes)
        transfer=(b['native_center']+raw-b['historical_center'] if method=='precalibration' else
                  b['native_center']+b['weight']*(raw-b['source_center']))
    return genes,(.5*(local[:,axis_map(native_genes,genes)]+transfer)).astype('f4')


def verify(root,folder):
    with np.load(folder/'sanger_return_components_forecast.npz') as f:
        ids=f['ids'];targets=f['genes'];names=list(f['methods'])
        expected={k:f['values'][names.index(v)] for k,v in
                  [('registered','equal_weight_return'),('precalibration','equal_raw_centered_patient_mix')]}
    with np.load(root/'analyses/2026-11-30-organoid-fitness/org_inputs.npz') as b:
        rows=axis_map(b['ids'],ids)
        q=dict(genes=b['genes'][::-1],tpm=np.exp2(b['expr'][rows,::-1].astype(float))-1,tissues=b['tissue'][rows],ids=ids)
    checks={}
    for method,forecast in expected.items():
        check={}
        for count in (1,len(ids)):
            query={k:(v if k=='genes' else v[:count]) for k,v in q.items()}
            genes,value=predict_return(root,folder,query,method)
            np.testing.assert_array_equal(genes,targets)
            delta=float(abs(value-forecast[:count]).max())
            np.testing.assert_allclose(value,forecast[:count],atol=5e-6,rtol=0)
            check[str(count)]=delta
        checks[method]=check
    (folder/'sanger_return_portable_replay.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','score','freeze-components','score-components','predict','verify'])
    parser.add_argument('root',type=Path);parser.add_argument('folder',type=Path)
    parser.add_argument('--query',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--method',choices=['registered','precalibration'],default='registered')
    args=parser.parse_args()
    if args.stage=='verify':verify(args.root,args.folder)
    elif args.stage=='predict':
        if not args.query or not args.output:parser.error('predict requires --query and --output')
        with np.load(args.query) as b:
            genes,fitness=predict_return(args.root,args.folder,b,args.method)
            ids=b['ids'] if 'ids' in b else np.arange(len(fitness)).astype(str)
            if len(set(ids))!=len(fitness):raise ValueError('Duplicate or missing organoid ID')
        np.savez_compressed(args.output,genes=genes,ids=ids,fitness=fitness)
    else:
        (freeze if args.stage.startswith('freeze') else score)(args.root,args.folder,'components' in args.stage)
