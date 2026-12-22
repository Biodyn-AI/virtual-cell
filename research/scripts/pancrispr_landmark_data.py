"""Register new Broad patients, request only landmark columns, and separately score held genes."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from organoid_adherent_transfer import download,MATRIX_URL
from organoid_fitness_score import patient_means
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_goloco import STUDY

META='2026-12-05-broad-organoid-cohort-metadata'
RELEASE='2026-12-05-broad-nextgen-index'


def gene_ids(labels):
    ids=[]
    for value in labels:
        m=re.search(r'\((\d+)\)\s*(?:\[CERES\])?$',value)
        if m is None:raise ValueError('Gene has no Entrez identifier: '+value)
        ids.append(m[1])
    if len(set(ids))!=len(ids):raise ValueError('Duplicated historical Entrez identifier')
    return np.array(ids)


def register(root):
    src=root/'source-archives';study=root/'analyses'/STUDY;study.mkdir(parents=True,exist_ok=True)
    if (study/'roster_seal.json').exists():raise FileExistsError('Cohort already registered')
    metadata=src/META;release=src/RELEASE;old=src/'organoid-fitness-published/depmap24q4';stats={}
    read=lambda directory,name: json.loads((directory/name).read_text())
    model=pd.DataFrame(read(metadata,'depmap_model_metadata.json'));screen=pd.DataFrame(read(metadata,'screen_metadata.json'))
    mc=pd.DataFrame(read(metadata,'modelcondition_metadata.json')); released=[s['id'] for s in read(release,'screen-samples.json')]
    f=pd.DataFrame(read(release,'screen-features.json')).set_index('id',verify_integrity=True)
    registry=screen.loc[screen.index.isin(released)&(screen.QCStatus=='PASS')&(screen.CanInclude=='True')].join(model[['PatientID','ModelType','EngineeredModel','OncotreeLineage','CellLineName']],on='ModelID').join(mc[['CellFormat','PrescreenTreatmentDrug']],on='ModelConditionID')
    used_model_ids=set();used_patients=set();historic_source=old/'CRISPRGeneEffect.csv'
    for fname in (old/'Model.csv',metadata/'23q2-Model.csv'):
        tab=pd.read_csv(fname,keep_default_na=False)
        used_model_ids.update(tab.ModelID);used_patients.update(tab.PatientID)
    used_model_ids.update(d['ModelID'] for d in read(release,'manuscript_433_control_screens.json'))
    used_model_ids.update(d['ModelID'] for d in read(release,'manuscript_94_screens.json'))
    used_model_ids.update(pd.read_csv(root/'analyses/2026-12-05-organoid-adherent-transfer/roster.csv').ModelID)
    prior=root/'analyses/2026-11-30-organoid-assay/priors.npz'
    with np.load(prior) as z:used_model_ids.update(z['line_ids']); sp=set(z['org_patients'])
    native=root/'analyses/2026-11-30-organoid-fitness/org_inputs.npz'
    with np.load(native) as z:sp.update(z['patient'])
    links=pd.read_csv(metadata/'sanger_passport_to_current_broad_patient.csv',keep_default_na=False)
    used_patients.update(links[links.SangerPatientID.isin(sp)].PatientID)
    used_patients.update(model.reindex(list(used_model_ids)).PatientID.dropna());used_patients.discard('')
    ok=(registry.ModelType=='Cell Line') & registry.PatientID.notna() & registry.PatientID.ne('') & registry.EngineeredModel.isna() & registry.PrescreenTreatmentDrug.isna() & ~registry.PatientID.isin(used_patients) & ~registry.ModelID.isin(used_model_ids)
    roster=registry[ok].sort_index().drop_duplicates('PatientID').copy()
    if len(roster)<15 or roster.OncotreeLineage.nunique()<3:raise ValueError('Insufficient eligible new patients')
    roster.to_csv(study/'roster.csv',index=False)
    historical=pd.read_csv(historic_source,index_col=0);ids=gene_ids(historical.columns)
    symbols=np.array([v.rsplit(' (',1)[0] for v in historical.columns]);historical.columns=ids
    with np.load(prior) as z: lines=z['line_ids']
    patients=model.loc[lines,'PatientID'].to_numpy(str);units=np.unique(patients)
    tissues=pd.Series(model.loc[lines,'OncotreeLineage'].to_numpy(),index=patients).groupby(level=0).first().loc[units].fillna('Unknown').to_numpy(str)
    if set(roster.PatientID)&set(units):raise ValueError('New donor appears in training')
    author=src/STUDY/'L200_landmark_genes.csv';full_pilot=gene_ids(pd.read_csv(author).feature)
    pilot=np.array([x for x in full_pilot if x in f.index and x in historical]);missing=np.setdiff1d(full_pilot,pilot)
    y=patient_means(historical.loc[lines].to_numpy(dtype='f4'),patients,units).astype('f4')
    eligible=np.isin(ids,f.index)&~np.isin(ids,full_pilot)&(np.isfinite(y).mean(0)>=.95)&~pd.Index(symbols).duplicated(keep=False)
    pid=axis_map(ids,pilot);training=study/'history.npz'
    np.savez_compressed(training,pilot=pilot,targets=ids[eligible],symbols=symbols[eligible],patients=units,tissues=tissues,train_y=y[:,eligible],train_pilot=y[:,pid],lines=lines)
    files=[metadata/'depmap_model_metadata.json',metadata/'screen_metadata.json',metadata/'modelcondition_metadata.json',metadata/'23q2-Model.csv',old/'Model.csv',historic_source,prior,native,author,release/'screen-features.json',release/'screen-samples.json',release/'manuscript_433_control_screens.json',release/'manuscript_94_screens.json',metadata/'sanger_passport_to_current_broad_patient.csv']
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),roster_sha256=digest(study/'roster.csv'),history_sha256=digest(training),training_lines=len(lines),training_patients=len(units),test_patients=len(roster),tissue_counts=roster.OncotreeLineage.value_counts().to_dict(),pilot=pilot.tolist(),missing_landmarks=missing.tolist(),possible_targets=int(eligible.sum()),sources={str(p.relative_to(root)):digest(p) for p in files})
    (study/'roster_seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def pilot_inputs(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/STUDY
    if (study/'pilot_seal.json').exists():raise FileExistsError('Pilot already frozen')
    seal=json.loads((study/'roster_seal.json').read_text());roster=pd.read_csv(study/'roster.csv')
    history=study/'history.npz'
    if digest(history)!=seal['history_sha256'] or digest(study/'roster.csv')!=seal['roster_sha256']:raise ValueError('Registered data changed')
    ids=roster.ScreenID.to_list();p=seal['pilot'];q=download(source/'pilot-responses',ids,[{'id':i} for i in p],MATRIX_URL)
    with np.load(history) as old:
        train=old['train_pilot'];median=np.nanmedian(train,axis=0);keep=np.isfinite(q).mean(1)>=.9
        if not np.isfinite(median).all():raise ValueError('Pilot has no historical median')
        dest=study/'inputs.npz';np.savez_compressed(dest,pilot=old['pilot'],targets=old['targets'],symbols=old['symbols'],
              train_pilot=np.where(np.isfinite(train),train,median).astype('f4'),test_pilot=np.where(np.isfinite(q[keep]),q[keep],median).astype('f4'),
              measured_pilot=np.isfinite(q[keep]),ids=roster.ScreenID.to_numpy(str)[keep],patients=roster.PatientID.to_numpy(str)[keep],tissues=roster.OncotreeLineage.to_numpy(str)[keep])
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),input_sha256=digest(dest),roster_seal_sha256=digest(study/'roster_seal.json'),observed_counts=dict(zip(ids,np.isfinite(q).sum(1).tolist())),excluded=roster.loc[~keep,'ScreenID'].tolist())
    (study/'pilot_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','pilot']);p.add_argument('root',type=Path);a=p.parse_args();(register if a.stage=='register' else pilot_inputs)(a.root)
