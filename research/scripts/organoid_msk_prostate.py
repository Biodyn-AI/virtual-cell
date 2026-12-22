"""Freeze existing organoid predictors on the public MSK prostate RNA series."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import re
import numpy as np
import pandas as pd

from f147t_colon_forecast import expression_axis
from organoid_recipient_calibration_return import predict_return
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_adherent import FIT
from predict_organoid_recipient_calibration import components
from predict_cell_fitness import organoid


STUDY='2026-12-05-msk-prostate'


def model_number(label):
    match=re.search(r'MSK[\s_-]*PC[Aa][\s_-]*0*(\d+)(?!\d)',str(label),re.I)
    return int(match.group(1)) if match else None


def identify_prior_donors(root):
    a=root/'analyses'; study=a/STUDY
    metadata=root/'source-archives/2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json'
    registry=pd.DataFrame(json.loads(metadata.read_text()))
    # The archived JSON is column-oriented and indexed by ACH. Join explicitly on its ModelID field.
    patient_for=registry.set_index('ModelID',verify_integrity=True).PatientID.dropna().to_dict()
    registry['number']=registry.CellLineName.map(model_number)
    named=registry[registry.number.notna()].set_index('number',verify_integrity=True)
    with np.load(study/'query.npz') as q:
        ids=q['ids']
    with np.load(a/FIT/'training.npz') as b:
        cohorts={'Cal36':set(b['cal_models'])}
    with np.load(a/'2026-11-30-organoid-assay/queries.npz') as b:
        cohorts['Dome94']=set(b['ids'])
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as b:
        cohorts['Training1046']=set(b['line_ids'])
    with np.load(a/'2026-12-05-organoid-trplet/train.npz') as b:
        cohorts['Trplet1121']=set(b['lines'])
    cohorts['Adherent14']=set(pd.read_csv(a/'2026-12-05-organoid-adherent-transfer/roster.csv').ModelID)
    prior_patients={k:{patient_for[identifier] for identifier in models if identifier in patient_for}
                    for k,models in cohorts.items()}
    rows=[]
    for label in ids:
        number=model_number(label)
        entry=named.loc[number] if number in named.index else {}
        model=entry.get('ModelID','');patient=entry.get('PatientID','')
        row=dict(id=label,ModelID=model,PatientID=patient,KnownBroadModel=bool(model))
        for cohort,models in cohorts.items():
            row[cohort]=model in models or patient in prior_patients[cohort]
        rows.append(row)
    result=pd.DataFrame(rows)
    canonical=['id','ModelID','PatientID','KnownBroadModel','Dome94','Cal36','Adherent14','Training1046','Trplet1121']
    # Preserve the independent audit's original column sequence as well as the evaluator's canonical file.
    outputs={study/'donor_metadata.csv':result[canonical].to_csv(index=False,lineterminator='\n').encode(),
             study/'audited_donor_metadata.csv':result.to_csv(index=False,lineterminator='\n').encode()}
    missing=[]
    for dest,payload in outputs.items():
        if not dest.exists():missing.append((dest,payload))
        elif dest.read_bytes()!=payload:raise ValueError(f'Frozen donor roster differs from source reconstruction: {dest}')
    for dest,payload in missing:
        # Link a completed file without replacing a roster published concurrently.
        with NamedTemporaryFile(dir=study) as staging:
            staging.write(payload)
            staging.flush()
            try:
                os.link(staging.name,dest)
            except FileExistsError:
                if dest.read_bytes()!=payload:raise ValueError(f'Frozen donor roster changed concurrently: {dest}')
    return result[canonical]


def freeze(root):
    a=root/'analyses'; study=a/STUDY;study.mkdir(parents=True,exist_ok=True)
    src=root/'source-archives'/STUDY
    if (study/'project_seal.json').exists():
        raise ValueError('These numerical forecasts have already been frozen')
    f=src/'tpm.csv.gz'
    t=pd.read_csv(f)
    labels=np.array([c for c in t if model_number(c) is not None])
    if len(labels)!=19 or len({model_number(c) for c in labels})!=19:
        raise ValueError('Expected nineteen independent model columns')
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as prev:
        genes=prev['genes'];median=np.exp2(np.median(prev['expr'][~prev['held']],axis=0).astype(float))-1
    source=root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz'
    mapping=pd.read_csv(source,sep='\t',usecols=['Symbol','Synonyms','dbXrefs'])
    pos,how=expression_axis(genes,t.Symbol.fillna('').tolist(),t.geneID.fillna('').str.split('.').str[0].tolist(),mapping)
    covered=pos>=0
    values=t[labels].to_numpy(dtype=float)
    covered[covered]=np.isfinite(values[pos[covered]]).all(1)
    if covered.mean()<.9 or (values[pos[covered]]<0).any():raise ValueError('RNA feature coverage or units differ')
    tpm=np.broadcast_to(median,(len(labels),len(genes))).copy();tpm[:,covered]=values[pos[covered]].T
    query=study/'query.npz'
    np.savez_compressed(query,genes=genes,tpm=tpm,ids=labels,tissues=np.repeat('Prostate',len(labels)))
    identify_prior_donors(root)
    with np.load(query) as q:
        targets,bank,names,coefficients,bins,_=components(a,a/FIT,q)
        registered=np.einsum('gm,mig->ig',coefficients[bins],np.stack([bank[n] for n in names])).astype('f4')
        bank['registered']=registered
        with np.load(a/FIT/'portable_anchor.npz') as anchor:
            if not np.array_equal(anchor['genes'],targets):raise ValueError('Different gene axes')
            b=anchor['anchor_433']
            bank['anchored_433']=b+anchor['weight_433']*(registered-anchor['center'])
            bank['static_433']=np.broadcast_to(b,registered.shape)
        bank['negative_own_log_tpm']=-np.log2(1+tpm[:,axis_map(genes,targets)])
        for k in ('registered','precalibration'):
            axis,v=predict_return(root,a/FIT,q,method=k);bank['sanger_'+k]=v[:,axis_map(axis,targets)]
        axis,v=organoid(a/'2026-11-30-organoid-fitness',q,False,'registered')
        bank['sanger_native']=v[:,axis_map(axis,targets)]
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as prior:
        rows=prior['lt']=='Prostate';cols=axis_map(prior['genes'],targets)
        y=prior['ly'][np.ix_(rows,cols)]
        if not len(y):raise ValueError('Missing prior prostate cell lines')
        for name,value in [('mean',y.mean(0)),('median',np.median(y,axis=0))]:
            bank['broad_prostate_'+name]=np.broadcast_to(value,registered.shape)
    out=study/'project_forecasts.npz';np.savez_compressed(out,genes=targets,ids=labels,methods=list(bank),fitness=np.stack(list(bank.values())).astype('f4'))
    archive=dict(rna_source_sha256=digest(f),start_features=len(t),features=len(genes),measured=int(covered.sum()),missing=genes[~covered].tolist(),
                 feature_mapping={n:int(np.sum((how==n)&covered)) for n in ('exact','gene_id','alias')},
                 minimum_raw_tpm_total=float(values.sum(0).min()),maximum_raw_tpm_total=float(values.sum(0).max()),
                 query_sha256=digest(query),forecast_sha256=digest(out),ids=labels.tolist(),target_count=len(targets),
                 methods=list(bank),prostate_reference_lines=len(y),source='GSE181374')
    (study/'project_seal.json').write_text(json.dumps(archive,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--audit-donors',action='store_true',help='Reconstruct or verify both frozen donor rosters from the existing RNA query without refitting predictions.')
    a=parser.parse_args()
    if a.audit_donors:
        identify_prior_donors(a.root)
    else:
        freeze(a.root)
