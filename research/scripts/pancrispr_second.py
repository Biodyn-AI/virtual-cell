"""Register a disjoint, historically catalogued cohort and apply the frozen L200 model."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL, download
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_independent import alias_key
from pancrispr_landmark import component_forecasts
from pancrispr_landmark_data import STUDY as PRIMARY, META, RELEASE


STUDY='2026-12-05-pancrispr-second'
FIELDS=('CellLineName','StrippedCellLineName','CCLEName','SangerModelID','RRID','WTSIMasterCellID','HCMIID')


def outcome_rows(path):
    # The CRISPR outcome matrices have one stable ACH identifier as the first field.
    # Parsing that field alone avoids using any numerical readout for eligibility.
    ids=set()
    with path.open('rb') as binary:
        next(binary)
        for row in binary:
            name=row.split(b',',1)[0].strip(b'"').decode()
            if not name.startswith('ACH-') or name in ids:raise ValueError('Ambiguous historical model identifier')
            ids.add(name)
    return ids


def aliases(row):
    for key in FIELDS:
        v=row.get(key);name=alias_key(key,'' if pd.isna(v) else v)
        if name:yield ('name' if key in FIELDS[:3] else key,name)


def identity_sets(rows,blocked):
    patients=set();names=set()
    for row in rows:
        if row.get('ModelID') in blocked:
            p=row.get('PatientID')
            if isinstance(p,str) and p:patients.add(p)
            names.update(aliases(row))
    return patients,names


def register(root):
    a=root/'analyses';s=root/'source-archives';study=a/STUDY;study.mkdir(exist_ok=True)
    if (study/'roster_seal.json').exists():raise ValueError('Second cohort is already registered')
    reg=s/META;new=s/RELEASE;old=s/'organoid-fitness-published/depmap24q4';trp=s/'organoid-fitness-published/trplet'
    read=lambda f:json.loads(f.read_text())
    current=pd.DataFrame(read(reg/'depmap_model_metadata.json'));oldmeta=pd.read_csv(old/'Model.csv',keep_default_na=False);trmeta=pd.read_csv(reg/'23q2-Model.csv',keep_default_na=False)
    records=current.to_dict('records')+oldmeta.to_dict('records')+trmeta.to_dict('records')
    prior={'24q4':old/'CRISPRGeneEffect.csv','23q2':trp/'CRISPR_DepMap_23Q2_Score_Chronos.csv','19q4':s/PRIMARY/'19q4_Achilles_gene_effect.csv'}
    groups={k:outcome_rows(v) for k,v in prior.items()};exposure=set.union(*groups.values())
    primary=pd.read_csv(a/PRIMARY/'roster.csv');adh=pd.read_csv(a/'2026-12-05-organoid-adherent-transfer/roster.csv')
    for f in ('manuscript_433_control_screens.json','manuscript_94_screens.json'):exposure.update(v['ModelID'] for v in read(new/f))
    exposure.update(primary.ModelID);exposure.update(adh.ModelID)
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as z:exposure.update(z['line_ids']);sg=set(z['org_patients'])
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as z:sg.update(z['patient'])
    links=pd.read_csv(reg/'sanger_passport_to_current_broad_patient.csv',keep_default_na=False)
    patients,alias=identity_sets(records,exposure);patients.update(primary.PatientID);patients.update(links.loc[links.SangerPatientID.isin(sg)&links.PatientID.ne(''),'PatientID'])
    # Include aliases from additional models of blocked patients, keeping identities
    # consistent where a model acquired a different name across releases.
    exposure.update(row['ModelID'] for row in records if row.get('PatientID') in patients)
    extra_pat,extra_alias=identity_sets(records,exposure);patients.update(extra_pat);alias.update(extra_alias)
    screen=pd.DataFrame(read(reg/'screen_metadata.json'));mc=pd.DataFrame(read(reg/'modelcondition_metadata.json'))
    available={e['id'] for e in read(new/'screen-samples.json')};r=screen.loc[screen.index.isin(available)].join(current[['PatientID','ModelType','EngineeredModel','OncotreeLineage','CellLineName']],on='ModelID').join(mc[['CellFormat','PrescreenTreatmentDrug']],on='ModelConditionID')
    in_old=set(oldmeta.ModelID);old_map=oldmeta.set_index('ModelID').PatientID.to_dict();own_alias={}
    for row in records:own_alias.setdefault(row['ModelID'],set()).update(aliases(row))
    reasons=Counter();candidates=[]
    for entry in r.sort_index().itertuples():
        flags=[('fails_qc',entry.QCStatus!='PASS' or entry.CanInclude!='True'),('not_reference_cell_line',entry.ModelType!='Cell Line' or pd.notna(entry.EngineeredModel) or pd.notna(entry.PrescreenTreatmentDrug)),('not_24q4_catalog',entry.ModelID not in in_old),('no_documented_patient_or_tissue',not isinstance(entry.PatientID,str) or not entry.PatientID or not isinstance(entry.OncotreeLineage,str)),('earlier_model_or_patient',entry.ModelID in exposure or entry.PatientID in patients or old_map.get(entry.ModelID) in patients),('earlier_matching_alias',bool(own_alias.get(entry.ModelID,set())&alias))]
        reject=next((k for k,exclude in flags if exclude),None)
        if reject:reasons[reject]+=1
        else:candidates.append(entry.ScreenID)
    roster=r.loc[candidates].sort_index().drop_duplicates('PatientID')
    if set(roster.PatientID)&set(primary.PatientID) or set(roster.ModelID)&exposure:raise ValueError('Exposure survived registration')
    roster.to_csv(study/'roster.csv',index=False);registered=read(a/PRIMARY/'roster_seal.json')
    info=dict(utc=datetime.now(timezone.utc).isoformat(),roster_sha256=digest(study/'roster.csv'),patients=len(roster),tissues=roster.OncotreeLineage.value_counts().to_dict(),eligible_screens=len(candidates),exclusions=dict(reasons),historical_sources={k:dict(models=len(groups[k]),sha256=digest(p)) for k,p in prior.items()},blocked_models=len(exposure),blocked_patients=len(patients),primary_ids_sha256=digest(a/PRIMARY/'roster.csv'),history_sha256=registered['history_sha256'],pilot=registered['pilot'])
    (study/'roster_seal.json').write_text(json.dumps(info,indent=2)+'\n');print(info['patients'],info['tissues'])

def pilot(root):
    a=root/'analyses'; study=a/STUDY; seal=json.loads((study/'roster_seal.json').read_text());s=root/'source-archives'/STUDY
    if (study/'pilot_seal.json').exists():raise ValueError('Second pilot already frozen')
    roster=pd.read_csv(study/'roster.csv');primary=pd.read_csv(a/PRIMARY/'roster.csv');hist=a/PRIMARY/'history.npz'
    if digest(study/'roster.csv')!=seal['roster_sha256'] or digest(hist)!=seal['history_sha256']:raise ValueError('Roster or historical model changed')
    if set(roster.ScreenID)&set(primary.ScreenID) or set(roster.PatientID)&set(primary.PatientID):raise ValueError('A primary cohort subject was requested')
    pilot=seal['pilot'];models=roster.ScreenID.tolist();matrix=download(s/'pilot-responses',models,[{'id':k} for k in pilot],MATRIX_URL)
    with np.load(hist) as h,np.load(a/PRIMARY/'inputs.npz') as prev:
        np.testing.assert_array_equal(pilot,h['pilot']);np.testing.assert_array_equal(pilot,prev['pilot']); keep=np.isfinite(matrix).mean(1)>=.9;median=np.nanmedian(h['train_pilot'],axis=0)
        q=np.where(np.isfinite(matrix[keep]),matrix[keep],median).astype('f4'); dest=study/'inputs.npz'
        np.savez_compressed(dest,pilot=h['pilot'],targets=h['targets'],symbols=h['symbols'],train_pilot=prev['train_pilot'],test_pilot=q,
                    measured_pilot=np.isfinite(matrix[keep]),ids=roster.ScreenID.to_numpy(str)[keep],patients=roster.PatientID.to_numpy(str)[keep],tissues=roster.OncotreeLineage.to_numpy(str)[keep])
    (study/'pilot_seal.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),input_sha256=digest(dest),roster_seal_sha256=digest(study/'roster_seal.json'),observed_counts=dict(zip(models,np.isfinite(matrix).sum(1).tolist())),excluded=roster.loc[~keep,'ScreenID'].tolist()),indent=2)+'\n')


def project(root):
    a=root/'analyses';study=a/STUDY;first=a/PRIMARY;src=first/'project_all.npz';inputs=study/'inputs.npz';roster=json.loads((study/'roster_seal.json').read_text())
    if (study/'project_all_seal.json').exists():raise ValueError('Secondary project bank already frozen')
    if digest(src)!=json.loads((first/'project_all_seal.json').read_text())['forecast_sha256'] or digest(inputs)!=json.loads((study/'pilot_seal.json').read_text())['input_sha256'] or digest(first/'history.npz')!=roster['history_sha256']:raise ValueError('Source scientific arrays changed')
    with np.load(src) as pre,np.load(first/'history.npz') as hist,np.load(inputs) as incoming,np.load(first/'inputs.npz') as original:
        genes=pre['genes'];symbols=pre['symbols'];cols=axis_map(hist['targets'],genes);yp=hist['train_y'][:,cols];xp=incoming['train_pilot'];q=np.vstack([original['test_pilot'][:1],incoming['test_pilot']]);features=pre['features'];names=pre['components'].tolist();weights=pre['weights'];bins=pre['bins']; global_w=pre['global_weights']
        np.testing.assert_array_equal(original['train_pilot'],xp)
        bank=component_forecasts(xp,yp,q,features);p=np.stack([bank[n] for n in names]);bank['project']=np.einsum('gm,mig->ig',weights[bins],p).astype('f4');bank['global']=np.einsum('m,mig->ig',global_w,p).astype('f4');bank['equal']=p.mean(0)
        previous=dict(zip(pre['names'],pre['forecasts']));diff={k:float(np.max(abs(v[0]-previous[k][0]))) for k,v in bank.items()}
        if max(diff.values())>2e-5:raise ValueError('Established pilot replay differs: '+str(diff))
        dest=study/'project_all.npz';np.savez_compressed(dest,genes=genes,symbols=symbols,ids=incoming['ids'],patients=incoming['patients'],tissue=incoming['tissues'],names=list(bank),forecasts=np.array([v[1:] for v in bank.values()]),bins=bins,weights=weights,global_weights=global_w,components=names,features=features)
    (study/'project_all_seal.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),source_head_sha256=digest(src),input_sha256=digest(inputs),forecast_sha256=digest(dest),historical_first_control_max_error=diff,genes=len(genes),patients=len(q)-1),indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['register','pilot','project']);cli.add_argument('root',type=Path);args=cli.parse_args()
    with threadpool_limits(3):{'register':register,'pilot':pilot,'project':project}[args.stage](args.root)
