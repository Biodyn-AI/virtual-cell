"""Transfer an organoid knockout forecast using conventional cells assayed by both labs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_recipient_calibration import kernels, local_ridge
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import paired

CURRENT = '2026-12-05-organoid-recipient-current36'
ADHERENT = '2026-12-05-organoid-adherent-transfer'
SANGER = '2026-11-30-organoid-fitness'
CONVENTIONAL = '2026-11-30-fitness-transfer'
STUDY = '2026-12-05-organoid-assay-bridge'


def fit_bridge(source, target):
    """Estimate gene slopes from matched conventional cells alone."""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.ndim != 2 or source.shape != target.shape or len(source) < 2:
        raise ValueError('Provide aligned cells by genes in both assays')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Paired controls must be complete')
    x = source - source.mean(0)
    y = target - target.mean(0)
    ss = (x*x).sum(0)
    if not (ss > 0).any():
        raise ValueError('The source has no between-cell variation')
    cov = (x*y).sum(0)
    common = np.clip(cov.sum()/ss.sum(), 0, 2)
    penalty = 40*np.median(ss[ss > 0]) / (len(x)-1)
    slope = np.clip((cov+penalty*common)/(ss+penalty), 0, 2)
    return dict(source=np.median(source,axis=0), target=np.median(target,axis=0),
                slope=slope, common=common)


def project(forecast, bridge):
    return bridge['target'] + bridge['slope']*(forecast-bridge['source'])


def ridge(train_x, train_y, query_x):
    gram, cross, _ = kernels(train_x,query_x)
    return local_ridge(train_y,gram,cross,4.)


def matched_lines(meta, cells, broad_ids, blocked_patients, blocked_broad):
    registry = meta[meta.model_type=='Cell Line'].copy()
    normalize = lambda name: re.sub('[^A-Z0-9]','',name.upper())
    registry.index = registry.model_name.map(normalize)
    registry = registry[~registry.index.duplicated(keep=False)]
    matched = registry.reindex([normalize(name) for name in cells]).copy()
    matched['cell'] = cells
    matched = matched[matched.BROAD_ID.isin(broad_ids) & ~matched.patient_id.isin(blocked_patients)
                      & ~matched.BROAD_ID.isin(blocked_broad) & matched.patient_id.ne('')]
    return matched[~matched.patient_id.duplicated(keep=False) & ~matched.BROAD_ID.duplicated(keep=False)]


def freeze(root):
    studies = root/'analyses'; study = studies/STUDY; study.mkdir(exist_ok=True)
    if (study/'seal.json').exists():
        raise FileExistsError('Forecasts already frozen; use the score action')
    broad = studies/CURRENT; adh = studies/ADHERENT; sanger = studies/SANGER
    controls=studies/CONVENTIONAL; metadata=root/'source-archives/2026-12-05-broad-organoid-cohort-metadata'
    roster = pd.read_csv(adh/'roster.csv').query('primary').set_index('ModelID',verify_integrity=True)
    mappings = pd.read_csv(metadata/'sanger_passport_to_current_broad_patient.csv',keep_default_na=False)
    registry = json.loads((metadata/'depmap_model_metadata.json').read_text())['PatientID']
    conventional_source=controls/'inputs.npz'; prior_source=studies/'2026-11-30-organoid-assay/priors.npz'
    native_source=sanger/'org_inputs.npz'; portable_source=broad/'portable_model.npz'
    target_source=broad/'sanger_return_components_forecast.npz'; weke_source=studies/'2026-12-05-weke/forecasts.npz'
    sources=[conventional_source,prior_source,native_source,portable_source,target_source,weke_source,adh/'query.npz',
             adh/'roster.csv',controls/'models.csv',metadata/'sanger_passport_to_current_broad_patient.csv',
             metadata/'depmap_model_metadata.json',broad/'training.json',adh/'project_forecasts.npz']
    info={}; hashes={}
    with np.load(conventional_source) as pair,np.load(prior_source) as pri,np.load(native_source) as native, np.load(portable_source) as b, np.load(target_source) as target, np.load(weke_source) as weke,np.load(adh/'query.npz') as aq:
        genes=np.array(sorted(set(pair['genes']) & set(pri['genes']) & set(b['genes']) & set(weke['genes'])))
        test_sanger=target['ids']; sp=target['patients']; broad_cal=json.loads((broad/'training.json').read_text())['calibration_units']
        blocked_sanger=set(sp)|set(pri['org_patients']); blocked_broad=set(broad_cal)|set(roster.PatientID)
        blocked_sanger.update(mappings[mappings.PatientID.isin(blocked_broad)].SangerPatientID)
        blocked_broad.update(mappings[mappings.SangerPatientID.isin(blocked_sanger)].PatientID)
        bad_broad_models={k for k,v in registry.items() if v in blocked_broad}
        matches=matched_lines(pd.read_csv(controls/'models.csv',keep_default_na=False),pair['cells'],pri['line_ids'],blocked_sanger,bad_broad_models)
        if len(matches)<90: raise ValueError('Insufficient uniquely matched conventional cells')
        matches[['cell','model_id','patient_id','BROAD_ID']].to_csv(study/'paired_cells.csv',index=False)
        conventional_genes=pair['genes']; prior_genes=pri['genes']; broad_rna=b['rna_genes']
        br=axis_map(pri['line_ids'],matches.BROAD_ID); sr=axis_map(pair['cells'],matches.cell)
        broad_y=pri['ly'][np.ix_(br,axis_map(prior_genes,genes))]
        sanger_y=pair['paired'][np.ix_(sr,axis_map(conventional_genes,genes))]
        broad_x=pri['lx'][br]; sanger_x=pair['expr'][sr]/np.log(2)
        rosters={'sanger':(test_sanger,sp,target['tissue']),
                 'broad':(roster.index.to_numpy(str),roster.PatientID.to_numpy(str),roster.tissue.to_numpy(str))}
        rna_query=aq['tpm'][axis_map(aq['ids'],roster.index)]; rna_query=np.log2(1+rna_query).astype('f4')
        old_x=native['expr'][axis_map(native['ids'],test_sanger)]; old_genes=native['genes']
        # The paired-cell RNA panel includes some transcripts missing in the organoid release.
        covered=np.isin(conventional_genes,old_genes);sanger_x=sanger_x[:,covered]
        conventional_genes=conventional_genes[covered]
        op=pri['org_patients']; donors=np.unique(op)
        organoid_x=patient_means(pri['ox'],op,donors); organoid_y=patient_means(pri['oy'][:,axis_map(prior_genes,genes)],op,donors)
        specs={'sanger':(broad_y,sanger_y,b['expression'],b['outcomes'][:,axis_map(b['genes'],genes)],old_x[:,axis_map(old_genes,broad_rna)],sanger_x,old_x[:,axis_map(old_genes,conventional_genes)]),
               'broad':(sanger_y,broad_y,organoid_x,organoid_y,rna_query[:,axis_map(aq['genes'],prior_genes)],broad_x,rna_query[:,axis_map(aq['genes'],prior_genes)])}
        for site,(source_y,recipient_y,ox,oy,qx,standard_x,standard_query) in specs.items():
            ids,patients,tissues=rosters[site]
            fit=fit_bridge(source_y,recipient_y)
            pred=ridge(ox,oy,qx); center=np.nanmedian(oy,axis=0); delta=fit['target']-fit['source']
            bank={'bridge_ridge':project(pred,fit),'direct_ridge':pred,'one_offset':pred+np.median(delta),
                  'gene_offset':pred+delta,'half_gene_offset':pred+.5*delta,
                  'pooled_slope':fit['target']+fit['common']*(pred-fit['source']),
                  'bridge_static':project(center,fit),'recipient_median':fit['target'],
                  'half_recipient_median':.5*(fit['target']+project(pred,fit)),
                  'recipient_conventional_ridge':ridge(standard_x,recipient_y,standard_query)}
            wrows=axis_map(weke['ids'],[('sanger/' if site=='sanger' else 'adherent/')+m for m in ids]);wcols=axis_map(weke['genes'],genes)
            for name,values in zip(weke['methods'],weke['forecasts']):bank['weke_'+name]=values[np.ix_(wrows,wcols)]
            if site=='sanger':
                for name,values in zip(target['methods'],target['values']):bank['historical_'+name]=values[:,axis_map(target['genes'],genes)]
            else:
                with np.load(adh/'project_forecasts.npz') as ref:
                    idx=np.ix_(axis_map(ref['ids'],ids),axis_map(ref['genes'],genes))
                    for name,v in zip(ref['methods'],ref['forecasts']):bank['historical_'+name]=v[idx]
            values=np.array([np.broadcast_to(z,pred.shape) for z in bank.values()],dtype='f4')
            if not np.isfinite(values).all():raise ValueError('Nonfinite predictions for '+site)
            dest=study/(site+'.npz');np.savez_compressed(dest,genes=genes,ids=ids,patients=patients,tissue=tissues,
                  methods=list(bank),forecasts=values,**fit)
            hashes[dest.name]=digest(dest);info[site]=dict(controls=len(matches),organoid_development_donors=len(oy),
                  recipient_donors=len(set(patients)),conventional_rna_features=standard_x.shape[1],organoid_rna_features=ox.shape[1],targets=len(genes),pooled_slope=float(fit['common']))
    hashes['paired_cells.csv']=digest(study/'paired_cells.csv')
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),files=hashes,cohorts=info,sources={str(p.relative_to(root)):digest(p) for p in sources})
    (study/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def score(root):
    studies=root/'analyses';study=studies/STUDY;seal=json.loads((study/'seal.json').read_text());report={}
    for name,h in seal['files'].items():
        if digest(study/name)!=h:raise ValueError('Frozen data changed: '+name)
    for site in ('sanger','broad'):
        with np.load(study/(site+'.npz')) as bank:
            genes=bank['genes'];ids=bank['ids'];patients=bank['patients'];units=np.unique(patients)
            tissues=pd.Series(bank['tissue'],index=patients).groupby(level=0).first().loc[units].to_numpy()
            if site=='sanger':
                native=studies/SANGER;truth=native/'org_truth.npy'
                with np.load(native/'org_inputs.npz') as meta, np.load(native/'org_rna.npz') as original:
                    rows=axis_map(meta['ids'][meta['held']],ids);cols=axis_map(original['genes'],genes)
                    obs=np.load(truth,mmap_mode='r')[np.ix_(rows,cols)]
            else:
                sub=studies/ADHERENT;truth=sub/'outcomes.npz'
                if digest(truth)!=json.loads((sub/'outcome_receipt.json').read_text())['sha256']:raise ValueError('Unexpected Broad outcomes')
                with np.load(truth) as actual:
                    symbols=actual['genes'];unique=~pd.Index(symbols).duplicated(keep=False)
                    obs=actual['outcomes'][axis_map(actual['ids'],ids)][:,unique][:,axis_map(symbols[unique],genes)]
            y=patient_means(obs,patients,units);metrics={};losses={}
            for name,forecast in zip(bank['methods'],bank['forecasts']):
                pred=patient_means(forecast,patients,units);e=np.nanmean(abs(y-pred),axis=1);losses[name]=e
                metrics[name]={'mae':float(e.mean()),'donor_mae':e.tolist(),'within_tissue':float(weighted_correlation(y,pred,tissues,np.ones((1,len(units))))[0])}
            draws=np.random.default_rng(1320904).integers(0,len(units),(10000,len(units)))
            groups={'paired_controls':[n for n in metrics if n!='bridge_ridge' and not n.startswith(('historical_','weke_'))],
                    'weke':[n for n in metrics if n.startswith('weke_')], 'previous':[n for n in metrics if n.startswith('historical_')]}
            comparisons={}
            for label,names in groups.items():
                best=min(names,key=lambda n:metrics[n]['mae']); comparisons[label]={'best':best,**paired(losses['bridge_ridge'],np.stack([losses[k] for k in names]),draws)}
            report[site]=dict(patients=units.tolist(),tissues=tissues.tolist(),measured=int(np.isfinite(y).sum()),methods=metrics,comparisons=comparisons,truth_sha256=digest(truth))
    (study/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['freeze','score']);parser.add_argument('root',type=Path)
    args=parser.parse_args();(freeze if args.action=='freeze' else score)(args.root)
