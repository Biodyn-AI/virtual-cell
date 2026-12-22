"""Use prior patients screened with the same library to calibrate a fixed landmark model."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL,download
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_landmark import component_forecasts
from pancrispr_landmark_data import META,RELEASE,STUDY

SECOND='2026-12-05-pancrispr-second'


def matched_delta(old,new):
    if old.shape!=new.shape or old.ndim!=2:raise ValueError('Historical reference matrices must align')
    diff=new-old;keep=np.isfinite(diff).sum(0)*2>=len(diff)
    shift=np.zeros(old.shape[1],dtype='f4');shift[keep]=np.nanmedian(diff[:,keep],axis=0)
    return shift,keep


def shift_input(measured,available,shift):
    return np.where(available,measured-shift,measured)


def register(root):
    src=root/'source-archives';study=root/'analyses'/STUDY;second=root/'analyses'/SECOND
    seal=study/'paired_controls_roster.json'
    if seal.exists():raise FileExistsError('Paired control roster already frozen')
    read=lambda folder,name:json.loads((src/folder/name).read_text());m=pd.DataFrame(read(META,'depmap_model_metadata.json'));sc=pd.DataFrame(read(META,'screen_metadata.json'));mc=pd.DataFrame(read(META,'modelcondition_metadata.json'))
    released={a['id'] for a in read(RELEASE,'screen-samples.json')};rosters=pd.concat([pd.read_csv(d/'roster.csv') for d in (study,second)]);libs=sorted(set(rosters.Library))
    with np.load(study/'history.npz') as h:lines=set(h['lines']);patients=set(h['patients'])
    s=sc[sc.index.isin(released)&sc.ModelID.isin(lines)&(sc.QCStatus=='PASS')&(sc.CanInclude=='True')&(sc.ScreenType=='2DS')].join(m[['PatientID','ModelType','EngineeredModel','OncotreeLineage']],on='ModelID').join(mc[['PrescreenTreatmentDrug']],on='ModelConditionID')
    s=s[s.PatientID.isin(patients)&~s.PatientID.isin(rosters.PatientID)&s.PrescreenTreatmentDrug.isna()&s.EngineeredModel.isna()&(s.ModelType=='Cell Line')]
    group=[]
    for lib in libs:
        sub=s[s.Library==lib].sort_index().drop_duplicates('PatientID').copy()
        sub['order']=sub.PatientID.map(lambda x:hashlib.sha256(('pancrispr-reference-v1/'+x).encode()).hexdigest());group.append(sub.sort_values('order').head(36))
    controls=pd.concat(group);dest=study/'paired_controls_roster.csv';controls.to_csv(dest,index=False)
    counts=controls.groupby('Library').size().to_dict();sel=controls.groupby('Library').PatientID.apply(set)
    seal.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),roster_sha256=digest(dest),counts=counts,unique_patients=controls.PatientID.nunique(),pairwise_overlap={a+'/'+b:len(sel[a]&sel[b]) for a in libs for b in libs if a<b},no_test_patients=not bool(set(rosters.PatientID)&set(controls.PatientID))),indent=2)+'\n')


def prepare(root):
    studies=root/'analyses';study=studies/STUDY;src=root/'source-archives'/STUDY;second=studies/SECOND
    sealed=study/'paired_query.json'
    if sealed.exists():raise FileExistsError('Paired queries already frozen')
    roster=study/'paired_controls_roster.csv'
    if digest(roster)!=json.loads((study/'paired_controls_roster.json').read_text())['roster_sha256']:raise ValueError('Control patients changed')
    controls=pd.read_csv(roster);libs=sorted(controls.Library.unique());raw=[];train=[];current=[];records={}
    with np.load(study/'history.npz') as h,np.load(study/'project_all.npz') as model:
        genes=model['genes'];pilot=h['pilot'];patients=h['patients'];features=[{'id':i} for i in np.r_[pilot,genes]];yc=h['train_y'][:,axis_map(h['targets'],genes)];xc=h['train_pilot'];historical=np.column_stack([xc,yc]);del yc
    for lib in libs:
        c=controls[controls.Library==lib];folder=src/('paired-controls-'+lib);v=download(folder,c.ScreenID.to_list(),features,MATRIX_URL).astype('f4');current.append(v);train.append(historical[axis_map(patients,c.PatientID)]);records[lib]=digest(folder/'requests.json')
    shifts=[];covers=[];medians=[];local_predictions={};offsets={}; all_ids=[];all_q=[];all_masks=[];all_libs=[]
    for folder in (study,second):
        roster=pd.read_csv(folder/'roster.csv').set_index('ScreenID')
        with np.load(folder/'inputs.npz') as z:
            if not np.array_equal(z['pilot'],pilot):raise ValueError('Different pilot orders')
            all_ids.extend(z['ids']);all_q.append(z['test_pilot']);all_masks.append(z['measured_pilot']);all_libs.extend(roster.loc[z['ids']].Library)
    all_libs=np.array(all_libs);query=np.vstack(all_q);mask=np.vstack(all_masks);adjusted=query.copy();cut=len(pilot)
    for i,lib in enumerate(libs):
        v,old=current[i],train[i]
        if len(v)<8:v,old=np.vstack(current),np.vstack(train)
        delta,good=matched_delta(old,v);shifts.append(delta[cut:]);covers.append(good[cut:]);test=all_libs==lib
        adjusted[test]=shift_input(query[test],mask[test],delta[:cut]);offsets[lib]=delta[:cut].tolist()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);center=np.nanmedian(v[:,cut:],axis=0);xcenter=np.nanmedian(v[:,:cut],axis=0)
        center=np.where(np.isfinite(center),center,np.nanmedian(old[:,cut:],axis=0));center=np.nan_to_num(center);medians.append(center)
        xcenter=np.where(np.isfinite(xcenter),xcenter,np.nanmedian(xc,axis=0));x=np.where(np.isfinite(v[:,:cut]),v[:,:cut],xcenter);y=np.where(np.isfinite(v[:,cut:]),v[:,cut:],center);xx=x-x.mean(0);sd=np.maximum(x.std(0),.035);xx=np.clip(xx/sd,-6,6);q=np.clip((query[test]-x.mean(0))/sd,-6,6);kernel=xx@xx.T/len(pilot);cross=q@xx.T/len(pilot)
        for strength in (.25,4.,16.):
            n='local_ridge_'+str(strength);local_predictions.setdefault(n,np.empty((len(query),len(genes)),dtype='f4'));local_predictions[n][test]=y.mean(0)+cross@np.linalg.solve(kernel+strength*np.eye(len(x)),y-y.mean(0))
    dest=study/'paired_query.npz';np.savez_compressed(dest,pilot=pilot,ids=np.array(all_ids),test_pilot=adjusted,library=all_libs)
    cal=study/'paired_parameters.npz';np.savez_compressed(cal,genes=genes,pilot=pilot,libraries=np.array(libs),shift=np.stack(shifts),eligible=np.logical_and.reduce(covers),medians=np.stack(medians),local_names=list(local_predictions),local=np.stack(list(local_predictions.values())),input_shift=np.array([offsets[k] for k in libs]))
    sealed.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),paired_query_sha256=digest(dest),parameters_sha256=digest(cal),controls=json.loads((study/'paired_controls_roster.json').read_text()),response_manifests=records,supported_targets=int(np.logical_and.reduce(covers).sum()),inputs=len(query)),indent=2)+'\n')


def apply_project(root):
    study=root/'analyses'/STUDY
    with np.load(study/'history.npz') as h,np.load(study/'inputs.npz') as first,np.load(study/'project_all.npz') as model,np.load(study/'paired_query.npz') as q:
        genes=model['genes'];features=model['features'];y=h['train_y'][:,axis_map(h['targets'],genes)];query=q['test_pilot'];ids=q['ids'];train=first['train_pilot']
        bank=component_forecasts(train,y,query,features);names=model['components'].tolist();pred=np.stack([bank[n] for n in names]);bank['project']=np.einsum('gm,mig->ig',model['weights'][model['bins']],pred).astype('f4');bank['global']=np.einsum('m,mig->ig',model['global_weights'],pred).astype('f4');bank['equal']=pred.mean(0)
    dest=study/'paired_project.npz';np.savez_compressed(dest,genes=genes,ids=ids,names=np.array(list(bank)),forecasts=np.array(list(bank.values()),dtype='f4'))
    (study/'paired_project.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=digest(dest),paired_query_sha256=digest(study/'paired_query.npz'),original_forecast_sha256=digest(study/'project_all.npz')),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','prepare','apply']);p.add_argument('root',type=Path);a=p.parse_args()
    with threadpool_limits(3):{'register':register,'prepare':prepare,'apply':apply_project}[a.action](a.root)
