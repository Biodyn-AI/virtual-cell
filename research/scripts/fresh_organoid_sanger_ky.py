"""Register Sanger-only conventional-cell screens and extract strictly masked development matrices."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import re
import zipfile
import numpy as np
from pancrispr_dempster_overlap import identity_keys
from organoid_trplet import digest

STUDY='2026-12-05-fresh-sanger-ky'
ZIP_SHA='52bc7a58e39cbe8b973a82868057431f4b645c325d4994d20f11531a875c9d46'
MEMBER='EssentialityMatrices/01_corrected_logFCs.tsv'


def select_received(records):
    chosen={}
    for row in sorted(records,key=lambda r:(r['sid'],r['cell'])):
        if not row['excluded']:chosen.setdefault(row['sp'],row)
    return list(chosen.values())


def records(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def model_names(value):return re.sub(r'[^A-Z0-9]','',value.upper())


def outcome_ids(path):
    with path.open('rb') as f:
        next(f)
        return {row.partition(b',')[0].decode().strip('"') for row in f}


def register(root):
    a=root/'analyses';s=root/'source-archives';study=a/STUDY;src=s/STUDY;meta=s/'2026-12-05-broad-organoid-cohort-metadata'
    if (study/'roster_seal.json').exists():raise ValueError('This roster is already frozen')
    f=a/'2026-11-30-fitness-transfer';m=json.loads((meta/'depmap_model_metadata.json').read_text())
    known_alias=json.loads((meta/'model_alias_metadata.json').read_text());passes=records(f/'models.csv');names=defaultdict(set);official=defaultdict(set);families=defaultdict(list)
    by_sid={row['model_id']:row for row in passes}
    for row in passes:
        sid=row['model_id'];families[row['patient_id']].append(row);official[model_names(row['model_name'])].add(sid)
        for v in [row['model_name'],*re.split('[,;|]',row['synonyms'])]:
            if v.strip():names[model_names(v)].add(sid)
    demo=json.loads((a/'2026-12-05-pancrispr-second/dempster_historical_exposure.json').read_text())['rows'];historic_families={r['patient'] for r in demo}
    prior_sanger=set();tested=set()
    for fname in ['manuscript_433_control_screens.json','manuscript_94_screens.json']:
        tested.update(x['ModelID'] for x in json.loads((s/'2026-12-05-broad-nextgen-index'/fname).read_text()))
    for key in ['2026-12-05-organoid-adherent-transfer','2026-12-05-pancrispr-landmark','2026-12-05-pancrispr-second']:
        tested.update(row['ModelID'] for row in records(a/key/'roster.csv'))
    for row in records(a/'2026-12-05-organoid-assay-bridge/paired_cells.csv'):
        tested.add(row['BROAD_ID']);prior_sanger.add(row['patient_id'])
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as z:prior_sanger.update(z['patient'])
    tested.update(json.loads((a/'2026-12-05-fresh-glioma/cns_source.json').read_text())['model_ids'])
    historical19=s/'2026-12-05-pancrispr-landmark/19q4_Achilles_gene_effect.csv'
    historical23=s/'organoid-fitness-published/trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv'
    historical24=s/'organoid-fitness-published/depmap24q4/CRISPRGeneEffect.csv'
    numeric={k:outcome_ids(p) for k,p in [('19Q4',historical19),('23Q2',historical23),('24Q4',historical24)]}
    registry19=defaultdict(set)
    for row in records(s/'2026-12-05-pancrispr-second/19q4_sample_info.csv'):
        keys=identity_keys(names=[row[k] for k in ('stripped_cell_line_name','CCLE_Name','alias')],sanger=row['Sanger_model_ID'],rrid=row['RRID'],cosmic=row['COSMIC_ID'])
        for key in keys:registry19[key].add(row['DepMap_ID'])
    bp_models=defaultdict(set);sp_bp=defaultdict(set);sid_broad=defaultdict(set)
    for mid,bp in m['PatientID'].items():
        if bp:bp_models[bp].add(mid)
    for mid,sid in known_alias['SangerModelID'].items():
        if sid:sid_broad[sid].add(mid)
    for row in records(meta/'23q2-Model.csv'):
        if row['PatientID']:bp_models[row['PatientID']].add(row['ModelID'])
        if row['SangerModelID']:sid_broad[row['SangerModelID']].add(row['ModelID'])
    for row in records(meta/'sanger_passport_to_current_broad_patient.csv'):
        if row['PatientID']:sp_bp[row['SangerPatientID']].add(row['PatientID'])
    head=json.loads((src/'matrix_headers.json').read_text())['columns'][1:];rows=[];unresolved={}
    for cell in head:
        # The two explicitly versioned HT-29 columns belong to the same exposed family.
        name=re.sub(r'v1\.[01]$','',cell) if cell.startswith('HT-29v') else cell
        matches=official[model_names(name)] or names[model_names(name)]
        if len(matches)!=1:unresolved[cell]=sorted(matches);continue
        sid=next(iter(matches));p=by_sid[sid];sp=p['patient_id'];broad=set();keys=set()
        for rel in families[sp]:
            if rel['BROAD_ID']:broad.add(rel['BROAD_ID'])
            broad.update(sid_broad[rel['model_id']])
            keys.update(identity_keys(names=[rel['model_name'],rel['synonyms'],rel['CCLE_ID']],sanger=rel['model_id'],rrid=rel['RRID'],cosmic=rel['COSMIC_ID']))
        for bp in sp_bp[sp]|{m['PatientID'].get(mid) for mid in broad}-{None,''}:broad.update(bp_models[bp])
        alias19=sorted(set().union(*(registry19[k] for k in keys))&numeric['19Q4'])
        later={k:sorted(v&broad) for k,v in numeric.items()}
        reason=''
        if sp in historic_families:reason='Dempster'
        elif not sp or not broad:reason='undocumented identity'
        elif p['model_type']!='Cell Line' or p['cancer_type'] in ('Non-Cancerous','Unknown','') or p['tissue_status']=='Normal':reason='not a documented malignant cell line'
        elif sp in prior_sanger or broad&tested:reason='previous test or control'
        elif later['19Q4'] or alias19:reason='19Q4 source overlap'
        rows.append(dict(cell=cell,sid=sid,sp=sp,tissue=p['tissue'],cancer_type=p['cancer_type'],broad_family=sorted(broad),historical=later,source19_aliases=alias19,excluded=reason))
    held=select_received(rows);history=select_received([dict(v,excluded='') for v in rows if v['excluded']=='Dempster' and not v['cell'].startswith('HT-29v')])
    if len(held)<15 or len(history)<90 or {r['sp'] for r in held}&{r['sp'] for r in history}:raise ValueError('Insufficient independent registered patients')
    later=Counter('/'.join(k for k in ['23Q2','24Q4'] if row['historical'][k]) or 'none' for row in held)
    archive=src/'essentiality_matrices.zip'
    if digest(archive)!=ZIP_SHA:raise ValueError('Original Sanger archive checksum differs from remote source')
    doc=Path(__file__).resolve().parents[1]/'docs/fresh_organoid_sanger_ky_plan.md'
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),published_source=ZIP_SHA,header_sha256=digest(src/'matrix_headers.json'),protocol_sha256=digest(doc),
                 source_columns=len(head),unresolved=unresolved,primary=held,development=history,exclusion_counts=dict(Counter(v['excluded'] or 'candidate' for v in rows)),
                 records=rows,later_integrated_measurements=later,training_numeric_sources=['Original Project Score among Dempster donors','19Q4 historical Broad pilots and frozen published forest'],new_target_numeric_cells_opened=0)
    (study/'roster_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('held',len(held),'training',len(history),'later releases',dict(later),'unresolved',unresolved,flush=True)


def restricted_read(lines,historical,held,pilot_symbols):
    reader=csv.reader(lines,delimiter='\t');columns=next(reader);hi=[columns.index(c) for c in historical];qi=[columns.index(c) for c in held]
    if set(historical)&set(held):raise ValueError('A held donor must not be in the development set')
    genes=[];known=[];pilot=[];query=[]
    def numbers(row,indices):return [float(row[j]) if row[j] not in ('NA','','NaN') else np.nan for j in indices]
    for row in reader:
        genes.append(row[0]);known.append(numbers(row,hi))
        # Never pass a held nonlandmark string to a numeric parser before the forecast seal.
        if row[0] in pilot_symbols:
            pilot.append(row[0]);query.append(numbers(row,qi))
    if len(set(genes))!=len(genes):raise ValueError('Duplicate Sanger gene labels')
    return genes,np.asarray(known).T,pilot,np.asarray(query).T


def prepare(root):
    study=root/'analyses'/STUDY;src=root/'source-archives'/STUDY;roster=json.loads((study/'roster_seal.json').read_text())
    target=study/'inputs.npz'
    if target.exists() or (study/'forecast_seal.json').exists():raise ValueError('Inputs are already sealed')
    pilots=root/'source-archives/2026-12-05-pancrispr-landmark/L200_landmark_genes.csv'
    requested=[r['feature'].split(' (')[0] for r in records(pilots)]
    historical=[r['cell'] for r in roster['development']];held=[r['cell'] for r in roster['primary']]
    with zipfile.ZipFile(src/'essentiality_matrices.zip') as archive,archive.open(MEMBER) as f:
        genes,y,observed_pilots,q=restricted_read(io.TextIOWrapper(f),historical,held,set(requested))
    pilot=[p for p in requested if p in observed_pilots];index={g:i for i,g in enumerate(genes)}
    eligible=[g for g,v in zip(genes,np.isfinite(y).mean(0)) if g not in requested and v>=.95]
    x=y[:,[index[p] for p in pilot]];q=q[:,[observed_pilots.index(p) for p in pilot]]
    mask=np.isfinite(q);median=np.nanmedian(x,axis=0)
    if not np.isfinite(median).all() or mask.mean(1).min()<.9:raise ValueError('The historical or held pilot panel lacks coverage')
    x=np.where(np.isfinite(x),x,median);q=np.where(mask,q,median)
    target_index=[index[g] for g in eligible]
    np.savez_compressed(target,genes=eligible,pilot=pilot,original_pilot=requested,train_x=x,query=q,query_observed=mask,train_y=y[:,target_index],
                        development=historical,patients=[r['sp'] for r in roster['primary']],ids=held,tissues=[r['tissue'] for r in roster['primary']],
                        development_tissue=[r['tissue'] for r in roster['development']])
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),sha256=digest(target),roster_sha256=digest(study/'roster_seal.json'),source_sha256=ZIP_SHA,
                 original_pilot=len(requested),received_landmarks=len(pilot),missing_landmarks=sorted(set(requested)-set(pilot)),
                 retained_targets=len(eligible),target_input_genes=len(genes),training_patients=len(historical),held_patients=len(held),held_nonpilot_values_parsed=0)
    (study/'inputs.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['register','prepare']);p.add_argument('root',type=Path);args=p.parse_args();{'register':register,'prepare':prepare}[args.stage](args.root)
