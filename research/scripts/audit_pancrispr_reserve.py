"""Independently replay reserve donor statistics, identity exclusion and release ordering."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import re
import numpy as np
from pancrispr_independent import alias_key,official_matrix,archive_hash,read_json
from pancrispr_independent_score import per_method,best_gap


RES='2026-12-05-pancrispr-reserve'
P='2026-12-05-pancrispr-landmark'
S='2026-12-05-pancrispr-second'


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def assay_ids(path):
    ids=set()
    with path.open('rb') as f:
        next(f)
        for row in f:ids.add(row.split(b',',1)[0].decode().strip('"'))
    if not all(re.fullmatch('ACH-[A-Z0-9]+',i) for i in ids):raise ValueError('Historical file first column is not model ID')
    return ids


def transpose_records(path):
    d=read_json(path);keys=set().union(*(set(mapping) for mapping in d.values()))
    return {i:{field:values.get(i) for field,values in d.items()} for i in keys}


def roster(root):
    a=root/'analyses';s=root/'source-archives';m=s/'2026-12-05-broad-organoid-cohort-metadata';index=s/'2026-12-05-broad-nextgen-index';old=s/'organoid-fitness-published';prior=s/RES
    model=transpose_records(m/'depmap_model_metadata.json');screen=transpose_records(m/'screen_metadata.json');conditions=transpose_records(m/'modelcondition_metadata.json')
    # A model and every typed alias form a connected component. Repeated breadth
    # expansion is replaced here by disjoint-set unions across each source record.
    parent={}
    def find(k):
        parent.setdefault(k,k)
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    def connect(model_id,field,value):
        if not isinstance(model_id,str) or not model_id:return
        norm=alias_key('CellLineName' if field=='name' else field,value)
        if not norm:return
        if field=='COSMIC':norm=norm.removesuffix('.0')
        x=find(('model',model_id));y=find((field,norm));parent[x]=y
    fields=['CellLineName','StrippedCellLineName','CCLEName','SangerModelID','RRID','WTSIMasterCellID','HCMIID','COSMIC','PatientID']
    for rec in [*model.values(),*transpose_records(m/'model_alias_metadata.json').values(),*rows(m/'23q2-Model.csv'),*rows(old/'depmap24q4/Model.csv')]:
        for field in fields:connect(rec.get('ModelID'),'name' if field in fields[:3] else field,rec.get(field))
    for src in (prior/'19q3_sample_info.csv',s/S/'19q4_sample_info.csv'):
        for rec in rows(src):
            ident=rec['DepMap_ID'];names=[rec.get('stripped_cell_line_name'),rec.get('CCLE_Name') or rec.get('CCLE Name'),*re.split('[;/|,]',rec['alias'])]
            for name in names:connect(ident,'name',name)
            for x,y in [('RRID','RRID'),('Sanger_model_ID','SangerModelID'),('COSMIC_ID','COSMIC')]:connect(ident,y,rec[x])
    exposed=assay_ids(s/P/'19q4_Achilles_gene_effect.csv')|{r['DepMap_ID'] for r in rows(prior/'19q3_Achilles_replicate_map.csv')};screens=set()
    for recs in [read_json(index/'manuscript_433_control_screens.json'),read_json(index/'manuscript_94_screens.json'),rows(a/P/'roster.csv'),rows(a/S/'roster.csv'),rows(a/'2026-12-05-organoid-adherent-transfer/roster.csv'),rows(m/'other_organoid_screens.csv')]:
        for rec in recs:exposed.add(rec['ModelID']);screens.add(rec['ScreenID'])
    for sample in screens:
        if sample in screen:exposed.add(screen[sample]['ModelID'])
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as z:exposed.update(z['line_ids']);sg=set(z['org_patients'])
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as z:sg.update(z['patient'])
    with np.load(a/'2026-11-30-fitness-transfer/inputs.npz') as z:sg.update(z['patients'])
    for v in read_json(s/'2026-12-05-fresh-sanger-ky/preliminary_identity_audit.json')['remaining']:exposed.update(v[3]);sg.add(v[2])
    with gzip.open(Path(__file__).resolve().parents[1]/'results/pancrispr_dempster_historical_exposure.json.gz','rt') as f:exposed.update(x['model'] for x in json.load(f)['rows'])
    mapped={r['PatientID'] for r in rows(m/'sanger_passport_to_current_broad_patient.csv') if r['SangerPatientID'] in sg and r['PatientID']}
    exposed.update(mid for mid,rec in model.items() if rec['PatientID'] in mapped)
    blocked={find(('model',v)) for v in exposed};release={v['id'] for v in read_json(index/'screen-samples.json')};donor={}
    era23=assay_ids(old/'trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv');era24=assay_ids(old/'depmap24q4/CRISPRGeneEffect.csv')
    for sid in sorted(release):
        sr=screen[sid];mid=sr['ModelID'];rec=model.get(mid,{});cond=conditions.get(sr['ModelConditionID'],{})
        if sid in screens or find(('model',mid)) in blocked:continue
        if sr['QCStatus']!='PASS' or sr['CanInclude']!='True' or sr['Library'] not in ('Avana','Humagne-CD'):continue
        if rec.get('ModelType')!='Cell Line' or not rec.get('OncotreeLineage') or not rec.get('PatientID') or cond.get('PrescreenTreatmentDrug') is not None:continue
        donor.setdefault(rec['PatientID'],(sid,mid,rec['EngineeredModel'] is None,mid in era23,mid in era24))
    reg=rows(a/RES/'roster.csv');actual={r['PatientID']:(r['ScreenID'],r['ModelID'],r['primary']=='True',r['used23']=='True',r['historical24']=='True') for r in reg}
    if actual!=donor:raise ValueError({'missing':set(donor.items())-set(actual.items()),'extra':set(actual.items())-set(donor.items())})
    return dict(patients=len(donor),primary=sum(v[2] for v in donor.values()),primary_old23=sum(v[2] and v[3] for v in donor.values()),
                primary_old24=sum(v[2] and v[4] for v in donor.values()),exposure_seed_models=len(exposed),release_screens=len(release),donor_screen_map={k:v[0] for k,v in donor.items()})


def run(root):
    p=root/'analyses'/RES;s=root/'source-archives'/RES;meta=roster(root);seal=read_json(p/'reserve_forecast_seal.json');held=read_json(p/'held_receipt.json');joint=read_json(p/'joint_seal.json')
    if not (datetime.fromisoformat(seal['utc'])<=datetime.fromisoformat(joint['utc'])<=datetime.fromisoformat(held['utc'])):raise ValueError('Release chronology changed')
    if any(archive_hash(p/n)!=h for n,h in [('reserve_forecasts.npz',seal['forecast_sha256']),('inputs.npz',seal['query_sha256']),('held.npz',held['sha256']),('joint_seal.json',held['joint_sha256'])]):raise ValueError('Source checksums differ')
    source=read_json(p/'scores.json');differences={};details={}
    with np.load(p/'reserve_forecasts.npz') as b,np.load(p/'inputs.npz') as q,np.load(p/'held.npz') as released:
        ids=q['ids'];np.testing.assert_equal(b['ids'],ids);np.testing.assert_equal(released['ids'],ids)
        raw,known=official_matrix(s/'pilot-responses',ids,q['pilot']);np.testing.assert_equal(q['fitness'],raw.astype('f4'))
        genes=released['genes'];truth,finite=official_matrix(s/'nonlandmark-official-responses',ids,genes);np.testing.assert_equal(truth,released['observed'])
        lookup={g:i for i,g in enumerate(b['genes'])};cols=[lookup[g] for g in genes];np.testing.assert_equal(b['genes'][b['eligible']],genes)
        names=b['methods'].tolist();cube=b['forecasts'];tissues=q['tissues'];primary=q['primary'];candidate='symmetric_unrestricted_fitted'
        for key,mask in [('primary',primary),('engineered',~primary)]:
            if not mask.any():continue
            expected=source['groups'][key];np.testing.assert_equal(ids[mask],expected['ids']);actual=truth[mask];t=tissues[mask];loss={};errs=defaultdict(list)
            for name,pred in zip(names,cube):
                record,by_donor=per_method(actual,pred[np.ix_(mask,cols)],t);loss[name]=by_donor;reference=expected['metrics'][name]
                for a,c in [('mean_patient_mae','mae'),('mean_patient_spearman','rank_correlation'),('sum_overlap','top100_matches'),('sum_depleted','top100_depleted')]:errs[c].append(abs(record[a]-reference[c]))
                if reference['within_tissue'] is not None:errs['within_tissue'].append(abs(record['tissue_gene_centered_pearson']-reference['within_tissue']))
                errs['by_donor'].append(float(np.max(np.abs(by_donor-reference['by_donor']))))
            rivals=[n for n in names if n!=candidate and not n.startswith('symmetric_replayed_project')]
            groups={'all alternatives':rivals,'published forest family':[n for n in rivals if n.startswith(('goloco_','symmetric_authored'))],
                    'modern forest family':[n for n in rivals if n.startswith(('refit_published_RF','symmetric_modern_RF'))],'original control model':['control_fitted'],'pooled combination':['symmetric_unrestricted_pooled']}
            draws=np.random.default_rng(81572).integers(0,len(t),(10000,len(t)));details[key]={}
            for label,choices in groups.items():
                chk=best_gap(loss,candidate,choices,draws);e=expected['comparisons'][label]
                if chk['best_reference']!=e['best']:raise ValueError('Best challenger differs')
                errs['paired_gain'].append(abs(chk['point']-e['gain']));errs['wins'].append(abs(int((loss[candidate]<loss[e['best']]).sum())-e['donor_wins']))
                if len(t)>1:errs['interval'].append(float(np.max(np.abs(np.array(chk['interval'])-e['ci95']))))
                details[key][label]=dict(best=e['best'],gain=chk['point'],ci95=chk['interval'] if len(t)>1 else None)
            differences[key]={n:max(v) for n,v in errs.items()}
    for key,values in differences.items():
        for name,err in values.items():
            if err>(2e-6 if name=='within_tissue' else 1e-10):raise ValueError((key,name,err))
    report=dict(roster=meta,forecast_sha256=seal['forecast_sha256'],joint_seal_sha256=held['joint_sha256'],groups=details,max_differences=differences,
                methods=len(names),targets=len(genes),observed=int(finite.sum()),pilot_exact=True,all_official_block_hashes_recomputed=True)
    (p/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(meta['patients'],meta['primary'],details['primary']['all alternatives'],differences)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();run(args.root)
