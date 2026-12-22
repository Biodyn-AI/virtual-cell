"""Audit historical CRISPR outcome row identities for the original Dempster donor split."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import numpy as np

from organoid_trplet import digest
from pancrispr_second import outcome_rows


def identity_keys(*,names=(),sanger='',rrid='',cosmic=''):
    keys=set()
    for text in names:
        for token in re.split('[;,|]',text):
            name=re.sub('[^A-Z0-9]','',token.upper())
            if len(name)>=3 and name not in ('NAN','UNKNOWN','NONE'):
                keys.add(('name',name))
    for label,value in [('sanger',sanger),('rrid',rrid.removeprefix('RRID:')),('cosmic',cosmic.removesuffix('.0'))]:
        if value and value not in ('-','NA','N/A'):
            keys.add((label,value.upper()))
    return keys


def summarize(direct,relatives,registry,aliases,measured):
    strong=set()
    named=set()
    for key in aliases:
        matches=registry.get(key,set())
        if len(matches)==1:
            (named if key[0]=='name' else strong).update(matches & measured)
    return dict(direct=direct in measured,patient_relative=sorted(set(relatives)&measured),
                strong_identity=sorted(strong),unique_name=sorted(named))


def read_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def run(root,output):
    source=root/'source-archives'
    transfer=root/'analyses/2026-11-30-fitness-transfer'
    new=source/'2026-12-05-broad-organoid-cohort-metadata'
    paths={'original_split':transfer/'inputs.npz','passport':transfer/'models.csv',
           'crosswalk':new/'sanger_passport_to_current_broad_patient.csv','current':new/'depmap_model_metadata.json',
           'metadata19':source/'2026-12-05-pancrispr-second/19q4_sample_info.csv','metadata23':new/'23q2-Model.csv',
           'matrix19':source/'2026-12-05-pancrispr-landmark/19q4_Achilles_gene_effect.csv',
           'matrix23':source/'organoid-fitness-published/trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv'}
    keys={}
    for label in ('19','23'):
        index=defaultdict(set)
        for row in read_rows(paths['metadata'+label]):
            if label=='19':
                model=row['DepMap_ID']
                aliases=identity_keys(names=[row[k] for k in ('stripped_cell_line_name','CCLE_Name','alias')],
                                      sanger=row['Sanger_model_ID'],rrid=row['RRID'],cosmic=row['COSMIC_ID'])
            else:
                model=row['ModelID']
                aliases=identity_keys(names=[row[k] for k in ('CellLineName','StrippedCellLineName','CCLEName')],
                                      sanger=row['SangerModelID'],rrid=row['RRID'],cosmic=row['COSMICID'])
            for key in aliases:
                index[key].add(model)
        keys[label]=index
    history={label:outcome_rows(paths['matrix'+label]) for label in keys}
    relatives=defaultdict(set)
    for model,patient in json.loads(paths['current'].read_text())['PatientID'].items():
        if patient:
            relatives[patient].add(model)
    for row in read_rows(paths['metadata23']):
        if row['PatientID']:
            relatives[row['PatientID']].add(row['ModelID'])
    sanger_to_broad=defaultdict(set)
    for row in read_rows(paths['crosswalk']):
        if row['PatientID']:
            sanger_to_broad[row['SangerPatientID']].add(row['PatientID'])
    passports=defaultdict(list)
    for row in read_rows(paths['passport']):
        if row['model_type']=='Cell Line':
            passports[row['patient_id']].append(row)
    receipts=[]
    with np.load(paths['original_split']) as data:
        cells,patients,dev=data['cells'],data['patients'],data['development']
    if len(set(patients))!=len(patients):
        raise ValueError('The Dempster split contains repeated patients')
    for cell,patient,development in zip(cells,patients,dev):
        family=passports[patient]
        direct=[row for row in family if identity_keys(names=[cell]) & identity_keys(names=[row['model_name']])]
        if len(direct)!=1 or not direct[0]['BROAD_ID']:
            raise ValueError('Cannot establish the source passport for '+cell)
        model=direct[0]['BROAD_ID']
        family_models={row['BROAD_ID'] for row in family}
        for related_patient in sanger_to_broad[patient]:
            family_models.update(relatives[related_patient])
        alias=set()
        for row in family:
            alias.update(identity_keys(names=[row['model_name'],row['synonyms'],row['CCLE_ID']],sanger=row['model_id'],
                                       rrid=row['RRID'],cosmic=row['COSMIC_ID']))
        releases={label:summarize(model,family_models-{model},keys[label],alias,measured) for label,measured in history.items()}
        receipts.append(dict(cell=cell,patient=patient,model=model,held=not bool(development),releases=releases))
    counts={}
    for group,rows in [('all',receipts),('held',[r for r in receipts if r['held']]),('development',[r for r in receipts if not r['held']])]:
        counts[group]={'patients':len(rows)}
        for label in history:
            period=[r['releases'][label] for r in rows]
            counts[group][label]={'direct':sum(r['direct'] for r in period),'exposed_by_any_identity':sum(any(r.values()) for r in period),
                                  'additional_by_relative_or_alias':[r['cell'] for r in rows if not r['releases'][label]['direct'] and any(r['releases'][label].values())]}
    report=dict(counts=counts,source_row_counts={k:len(v) for k,v in history.items()},sources={k:digest(v) for k,v in paths.items()},rows=receipts)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.root,args.output)
