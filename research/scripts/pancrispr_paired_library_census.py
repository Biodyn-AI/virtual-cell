"""Count untouched, naturally paired CRISPR libraries using local identifiers and catalogs."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from organoid_trplet import digest
from pancrispr_independent import alias_key
from pancrispr_second import aliases,outcome_rows
from pancrispr_reserve import linked_models

STUDY='2026-12-05-pancrispr-paired-libraries'


def inventory(root):
    a=root/'analyses';s=root/'source-archives';m=s/'2026-12-05-broad-organoid-cohort-metadata';index=s/'2026-12-05-broad-nextgen-index'
    old=s/'organoid-fitness-published';folder=a/STUDY;folder.mkdir(exist_ok=True)
    files={}
    def records(f):
        files[str(f.relative_to(root))]=digest(f)
        return json.loads(f.read_text())
    def table(f):
        files[str(f.relative_to(root))]=digest(f)
        return pd.read_csv(f,dtype=str,keep_default_na=False)
    model=pd.DataFrame(records(m/'depmap_model_metadata.json'));screen=pd.DataFrame(records(m/'screen_metadata.json'))
    cond=pd.DataFrame(records(m/'modelcondition_metadata.json')); ident=defaultdict(set)
    models=[*model.to_dict('records'),*pd.DataFrame(records(m/'model_alias_metadata.json')).to_dict('records'),
            *table(old/'depmap24q4/Model.csv').to_dict('records'),*table(m/'23q2-Model.csv').to_dict('records')]
    for row in models:
        identifier=row['ModelID'];ident[identifier].update(aliases(row))
        if pd.notna(row.get('PatientID')) and row.get('PatientID'):ident[identifier].add(('patient',row['PatientID']))
        cosmic=alias_key('COSMIC',row.get('COSMIC'))
        if cosmic:ident[identifier].add(('COSMIC',cosmic.removesuffix('.0')))
    for f in [s/'2026-12-05-pancrispr-reserve/19q3_sample_info.csv',s/'2026-12-05-pancrispr-second/19q4_sample_info.csv']:
        for row in table(f).to_dict('records'):
            pairs=[('name',row['stripped_cell_line_name']),('name',row.get('CCLE_Name') or row.get('CCLE Name')),
                   ('SangerModelID',row['Sanger_model_ID']),('RRID',row['RRID']),('COSMIC',row['COSMIC_ID'].removesuffix('.0'))]
            pairs.extend(('name',n) for n in re.split(r'[;/|,]',row['alias']))
            for k,v in pairs:
                value=alias_key('CellLineName' if k=='name' else k,v)
                if value:ident[row['DepMap_ID']].add((k,value))
    available={row['id'] for row in records(index/'screen-samples.json')}
    q=screen.join(model[['PatientID','CellLineName','ModelType','EngineeredModel','OncotreeLineage']],on='ModelID').join(cond[['CellFormat','PrescreenTreatmentDrug']],on='ModelConditionID')
    valid=q.index.isin(available)&q.QCStatus.eq('PASS')&q.CanInclude.eq('True')&q.ScreenType.eq('2DS')&q.Library.isin(['Avana','Humagne-CD'])&q.ModelType.eq('Cell Line')&q.EngineeredModel.isna()&q.PrescreenTreatmentDrug.isna()&q.PatientID.notna()&q.OncotreeLineage.notna()
    eligible=q[valid];groups=eligible.groupby('ModelConditionID');exact=groups.filter(lambda x:x.Library.nunique()==2)
    any_model=eligible.groupby('PatientID').filter(lambda x:x.Library.nunique()==2)
    cohorts={}
    for n in ['landmark','second','reserve','avana-refit']:
        rf=table(a/('2026-12-05-pancrispr-'+n)/'roster.csv');cohorts[n]=set(rf.ModelID)
    cohorts['controls_70']=set(table(a/'2026-12-05-pancrispr-landmark/paired_controls_roster.csv').ModelID)
    for n in ('433_control','94'):
        cohorts['screen_'+n]={v['ModelID'] for v in records(index/('manuscript_'+n+'_screens.json'))}
    ky=records(a/'2026-12-05-fresh-sanger-ky/roster_seal.json');ava=records(a/'2026-12-05-fresh-sanger-avana/roster_seal.json')
    links=table(m/'sanger_passport_to_current_broad_patient.csv')
    for n in ('primary','development'):
        patients=set(links.loc[links.SangerPatientID.isin([r['sp'] for r in ky[n]]),'PatientID'])-{''}
        families={k for row in ky[n] for k in row['broad_family']}
        families.update(model.index[model.PatientID.isin(patients)])
        cohorts['sanger_'+n]=families
        cohorts['sanger_avana_'+n]={r['broad'] for r in ava[n]}
    for label,path in [('organoid_14',a/'2026-12-05-organoid-adherent-transfer/roster.csv'),('other_organoids',m/'other_organoid_screens.csv')]:
        cohorts[label]=set(table(path).ModelID)
    dempster=json.loads(gzip.decompress((Path(__file__).resolve().parents[1]/'results/pancrispr_dempster_historical_exposure.json.gz').read_bytes()))
    cohorts['dempster_147']={r['model'] for r in dempster['rows']}
    with np.load(a/'2026-12-05-pancrispr-landmark/history.npz') as z:
        historical=set(z['lines']);historic_pat=set(z['patients'])
    training={'source_1009':historical,'source_19q3':set(table(s/'2026-12-05-pancrispr-reserve/19q3_Achilles_replicate_map.csv').DepMap_ID)}
    # Row identifier only; no target or pilot value is parsed in these old exposures.
    for tag,f in [('publication_19q4',s/'2026-12-05-pancrispr-landmark/19q4_Achilles_gene_effect.csv'),('release_23q2',old/'trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv')]:
        training[tag]=outcome_rows(f)
    exposure={**cohorts,**training}
    def row_record(donor,part):
        models=set(part.ModelID);family=linked_models(models,ident);names=sorted({str(k) for k in part.CellLineName});tissues=sorted(set(part.OncotreeLineage))
        if len(tissues)!=1:raise ValueError('Ambiguous tissue for a donor')
        return dict(patient=str(donor),models=sorted(models),aliases=sorted(family),names=names,tissue=tissues[0],
                    by_library={lib:sorted(part.index[part.Library==lib]) for lib in ('Avana','Humagne-CD')},
                    conditions=sorted(set(part.ModelConditionID)),overlap={k:bool(family&v) for k,v in exposure.items()},
                    historical_patient=donor in historic_pat)
    rows=[row_record(p,g) for p,g in exact.groupby('PatientID')]
    extra=[row_record(p,g) for p,g in any_model[~any_model.PatientID.isin(exact.PatientID)].groupby('PatientID')]
    for r in rows+extra:
        r['excluded_measured_cohorts']=[k for k in cohorts if r['overlap'][k]]
        r['eligible_after_refit']=not r['excluded_measured_cohorts']
        r['eligible_unchanged_source']=r['eligible_after_refit'] and not any(r['overlap'][k] for k in training) and not r['historical_patient']
    desc=dict(utc=datetime.now(timezone.utc).isoformat(),criteria='Available 26Q3 screen, QC PASS, CanInclude, nonengineered cancer cell line, untreated, 2DS, exact same model condition and both libraries',
              candidate_2ds_screens=len(eligible),same_patient_any_condition=len(set(any_model.PatientID)),same_model=len(set(exact.ModelID)),same_condition=len(set(exact.ModelConditionID)),
              distinct_exact_patients=len(rows),same_patient_but_different_conditions=extra,rows=rows,
              overlap_counts={k:sum(r['overlap'][k] for r in rows) for k in exposure},
              retained_after_refit=sum(r['eligible_after_refit'] for r in rows),retained_unchanged=sum(r['eligible_unchanged_source'] for r in rows),
              source_metadata_hashes=files,new_numerical_requests=0)
    dest=folder/'metadata_census.json';dest.write_text(json.dumps(desc,indent=2)+'\n')
    print(len(rows),desc['overlap_counts'],desc['retained_after_refit'],desc['retained_unchanged']);print([(r['names'],r['patient'],r['overlap']) for r in rows if r['eligible_after_refit']]);print(digest(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);inventory(p.parse_args().root)
