"""Prepare paired-library landmark inputs and restrict all target acquisition to sealed predictions."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
from organoid_adherent_transfer import MATRIX_URL,download
from organoid_trplet import digest
from pancrispr_paired_library_census import STUDY

PROJECT=Path(__file__).resolve().parents[1]
PLAN=PROJECT/'docs/pancrispr_paired_library_plan.md'


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def clock():
    return datetime.now(timezone.utc).isoformat()


def prepare(root):
    study=root/'analyses'/STUDY
    if (study/'roster_seal.json').exists():raise FileExistsError('Roster already frozen')
    census=study/'metadata_census.json';source=json.loads(census.read_text());entries=[];family=set()
    for r in source['rows']:
        if len(r['conditions'])!=1 or len(r['models'])!=1:raise ValueError('Different cell conditions')
        if family&set(r['aliases']):raise ValueError('Nonunique patient family');
        family.update(r['aliases'])
        for lib,screens in r['by_library'].items():
            if len(screens)!=1:raise ValueError('Duplicate screen within library')
            entries.append(dict(ScreenID=screens[0],PatientID=r['patient'],ModelID=r['models'][0],ModelConditionID=r['conditions'][0],
                                Library=lib,ScreenType='2DS',OncotreeLineage=r['tissue'],CellLineName=r['names'][0],primary=True,
                                outside_previous_cohorts=r['eligible_after_refit']))
    df=pd.DataFrame(entries).sort_values(['PatientID','Library']);dest=study/'roster.csv';df.to_csv(dest,index=False)
    a=root/'analyses/2026-12-05-pancrispr-landmark'
    with np.load(a/'history.npz') as z:
        hpatients=z['patients'];hlines=z['lines']
    old=pd.read_csv(a/'paired_controls_roster.csv')
    model_table=pd.DataFrame(json.loads((root/'source-archives/2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json').read_text()))
    receiving=set(df.PatientID)|set(model_table[model_table.index.isin(family)].PatientID.dropna());omit=np.isin(hpatients,list(receiving))
    no_control=old.PatientID.isin(receiving)|old.ModelID.isin(family)
    split=study/'refit_training.json'
    write(split,dict(historical_excluded_patients=sorted(set(hpatients[omit].tolist())),training_patients=sorted(set(hpatients[~omit].tolist())),
         excluded_models=sorted(family),historical_excluded_lines=sorted(set(hlines.tolist())&family),excluded_control_ids=sorted(old.ScreenID[no_control]),
         allowed_control_ids=sorted(old.ScreenID[~no_control]),excluded_control_patients=sorted(set(old.PatientID[no_control])),
         allowed_control_patients=sorted(set(old.PatientID[~no_control])),receiving_patients=sorted(set(df.PatientID))))
    write(study/'roster_seal.json',dict(utc=clock(),roster_sha256=digest(dest),census_sha256=digest(census),plan_sha256=digest(PLAN),
          refit_training_sha256=digest(split),screens=len(df),patients=df.PatientID.nunique(),outside_previous_cohorts=int(df.loc[df.outside_previous_cohorts,'PatientID'].nunique()),
          historical_removed=int(omit.sum()),controls_removed=int(no_control.sum()),remaining_library_controls=old[~no_control].Library.value_counts().to_dict()))


def pilots(root):
    study=root/'analyses'/STUDY;seal=json.loads((study/'roster_seal.json').read_text());roster=study/'roster.csv'
    if (study/'pilot_seal.json').exists():raise FileExistsError('Pilots already frozen')
    if digest(roster)!=seal['roster_sha256'] or digest(PLAN)!=seal['plan_sha256']:raise ValueError('Changed registered design')
    rows=pd.read_csv(roster);ids=rows.ScreenID.to_numpy(str)
    with np.load(root/'analyses/2026-12-05-pancrispr-landmark/inputs.npz') as z: genes=z['pilot']
    vals=fetch(root,'pilot-responses',ids,genes)
    if not (np.isfinite(vals).mean(1)>=.90).all():raise ValueError('A screen fails minimum landmark coverage')
    dest=study/'inputs.npz';np.savez_compressed(dest,ids=ids,patients=rows.PatientID.to_numpy(str),library=rows.Library.to_numpy(str),tissues=rows.OncotreeLineage.to_numpy(str),
                          pilot=genes,fitness=vals.astype('f4'),primary=np.ones(len(ids),bool),outside=rows.outside_previous_cohorts)
    write(study/'pilot_seal.json',dict(utc=clock(),input_sha256=digest(dest),roster_sha256=digest(roster),minimum_observed=int(np.isfinite(vals).sum(1).min())))


def fetch(root,stage,ids,genes):
    blocks=[]
    for start in range(0,len(ids),30):
        folder=root/'source-archives'/STUDY/stage/f'batch-{start:04d}';folder.mkdir(exist_ok=True,parents=True)
        blocks.append(download(folder,ids[start:start+30].tolist(),[{'id':g} for g in genes],MATRIX_URL))
    return np.vstack(blocks)


def gate(root):
    s=root/'analyses'/STUDY
    if (s/'held.npz').exists() or (s/'joint_seal.json').exists():raise FileExistsError('Already sealed or acquired')
    roster=json.loads((s/'roster_seal.json').read_text());q=s/'inputs.npz';qs=json.loads((s/'pilot_seal.json').read_text());f=s/'clean_refit/paired_forecasts.npz';fs=s/'clean_refit/paired_forecast_seal.json'
    if digest(PLAN)!=roster['plan_sha256'] or digest(f)!=json.loads(fs.read_text())['forecast_sha256'] or digest(q)!=qs['input_sha256']:
        raise ValueError('Frozen bank or design changed')
    with np.load(f) as b,np.load(q) as z:
        for field in ('ids','patients','library'):np.testing.assert_array_equal(b[field],z[field])
        if not {'control_fitted','project__both_shifts'}<=set(b['methods']):raise ValueError('Missing main comparison')
        if b['forecasts'].shape!=(len(b['methods']),len(b['ids']),len(b['genes'])) or not np.isfinite(b['forecasts'][:,:,b['eligible']]).all():raise ValueError('Invalid forecast matrix')
        if np.any(b['eligible']&~b['registered_panel']) or set(b['genes'][b['eligible']])&set(z['pilot']):raise ValueError('Invalid target registration')
        genes=b['genes'][b['eligible']].tolist();ids=z['ids'].tolist()
    write(s/'joint_seal.json',dict(utc=clock(),primary=['control_fitted','project__both_shifts'],ids=ids,genes=genes,forecast_sha256=digest(f),forecast_seal_sha256=digest(fs),
         pilot_sha256=digest(q),plan_sha256=digest(PLAN),roster_sha256=roster['roster_sha256'],split_sha256=roster['refit_training_sha256']))


def acquire(root):
    s=root/'analyses'/STUDY;file=s/'held.npz'
    if file.exists():raise FileExistsError('Held cells already collected')
    j=s/'joint_seal.json';seal=json.loads(j.read_text())
    for path,key in [(s/'clean_refit/paired_forecasts.npz','forecast_sha256'),(s/'clean_refit/paired_forecast_seal.json','forecast_seal_sha256'),(s/'inputs.npz','pilot_sha256'),(s/'roster.csv','roster_sha256'),(PLAN,'plan_sha256'),(s/'refit_training.json','split_sha256')]:
        if digest(path)!=seal[key]:raise ValueError('Invalid acquisition gate '+str(path))
    ids=np.array(seal['ids']);genes=np.array(seal['genes']);values=fetch(root,'target-responses',ids,genes)
    np.savez_compressed(file,ids=ids,genes=genes,observed=values)
    write(s/'held_receipt.json',dict(utc=clock(),sha256=digest(file),joint_sha256=digest(j),
         requests={p.parent.name:digest(p) for p in (root/'source-archives'/STUDY/'target-responses').glob('*/requests.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','pilots','gate','acquire'));p.add_argument('root',type=Path);args=p.parse_args()
    {'prepare':prepare,'pilots':pilots,'gate':gate,'acquire':acquire}[args.stage](args.root)
