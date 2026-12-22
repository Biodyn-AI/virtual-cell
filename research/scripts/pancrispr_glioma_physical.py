"""Transfer a 16-knockout GSC landmark pilot to a separate whole-genome assay."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from fresh_organoid_glioma_score import evaluate as rank_agreement
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_glioma_pilot_data import axes,read_allowed
from pancrispr_glioma_pilot_models import forest_bank
from pancrispr_glioma_pilot_score import evaluate
from pancrispr_physical_replication import fit_components

STUDY='2026-12-05-pancrispr-glioma-physical'


def donor_columns(header):
    columns={}
    for col,name in header.items():
        name=name.removesuffix('_L')
        # Withhold G532 and its recurrent derivative as the same patient.
        if name=='G532R':
            name='G532'
        if re.fullmatch(r'(?:G|BT)[0-9]+',name):
            if name in columns:
                raise ValueError('Multiple donor aliases in one screen')
            columns[name]=col
    return columns


def recorded(values,genes,columns):
    return np.array([[values[g][col] for g in genes] for col in columns],dtype=float)


def measurement_files(root):
    source=root/'source-archives/2026-12-05-fresh-glioma'
    return source/'assay_macleod_s4.xlsx',source/'assay_richards_s9.xlsx'


def freeze(root):
    study=root/'analyses'/STUDY
    study.mkdir(exist_ok=True)
    if (study/'forecast_seal.json').exists():
        raise FileExistsError('Glioma transfer already frozen')
    local,richards=measurement_files(root)
    local_header,lg=axes(local,'GBM5K_qBF',1,2)
    rich_header,rg=axes(richards,'Sheet1',1,1)
    lc,rc=donor_columns(local_header),donor_columns(rich_header)
    historic=sorted(set(lc)-set(rc))
    physical=sorted(set(lc)&set(rc))
    whole=sorted(rc)
    landmark_file=root/'source-archives/2026-12-05-pancrispr-landmark/L200_landmark_genes.csv'
    excluded={s.split(' (')[0] for s in pd.read_csv(landmark_file).feature}
    pilot=np.array(sorted(excluded & set(lg) & set(rg)))
    targets=np.array(sorted((set(lg)&set(rg))-excluded-{'luciferase','Luciferase'}))
    if (len(historic),len(physical),len(whole),len(pilot))!=(16,7,11,16):
        raise ValueError('Schema differs from the predeclared transfer design')
    # Local nonlandmarks are exposed exclusively on the historical donors. The
    # Richards workbook exposes just pilot cells, even for the paired donors.
    hcols=[lc[d] for d in historic]
    paired_cols=[lc[d] for d in physical]
    local_reads={g:hcols for g in targets}
    local_reads.update({g:hcols+paired_cols for g in pilot})
    local_obs=read_allowed(local,'GBM5K_qBF',local_reads,1,2)
    rich_obs=read_allowed(richards,'Sheet1',{g:list(rc.values()) for g in pilot},1,1)
    x=recorded(local_obs,pilot,hcols)
    y=recorded(local_obs,targets,hcols)
    q=recorded(local_obs,pilot,paired_cols)
    r=recorded(rich_obs,pilot,[rc[d] for d in whole])
    if min(np.isfinite(arr).mean(1).min() for arr in (x,q,r))<.8:
        raise ValueError('Insufficient pilot coverage in a donor')
    eligible=np.isfinite(y).mean(0)>=.8
    y=y[:,eligible]
    targets=targets[eligible]
    median=np.nanmedian(x,axis=0)
    x,q,r=(np.where(np.isfinite(arr),arr,median) for arr in (x,q,r))
    query=np.vstack((q,r))
    bank=fit_components(x,y,query,np.zeros((len(targets),1),dtype=int),np.array(historic))
    del bank['published_features_ridge']
    common,published,coverage=forest_bank(root,pilot,x,query,targets,y)
    files={}
    def save(name,genes,table):
        target=study/(name+'.npz')
        np.savez_compressed(target,genes=genes,pilot=pilot,targets=targets,train=historic,paired=physical,whole=whole,
                            methods=list(table),forecast=np.stack(list(table.values())).astype('f4'))
        files[target.name]=digest(target)
    save('local',targets,bank)
    if published:
        use=axis_map(targets,common)
        save('published',common,{**{n:p[:,use] for n,p in bank.items()},**published})
    sources={p.name:digest(p) for p in (local,richards,landmark_file)}
    info=dict(utc=datetime.now(timezone.utc).isoformat(),files=files,sources=sources,pilot=pilot.tolist(),target_count=len(targets),
              historic=historic,physical=physical,whole=whole,forest_coverage=coverage,
              permitted_numeric=dict(local_train=int(x.size+y.size),local_held_pilot=int(q.size),richards_held_pilot=int(r.size),
                                     local_held_nonlandmark=0,richards_held_nonlandmark=0))
    (study/'forecast_seal.json').write_text(json.dumps(info,indent=2)+'\n')


def score(root):
    study=root/'analyses'/STUDY
    if (study/'scores.json').exists():
        raise FileExistsError('Exploratory results already exist')
    seal=json.loads((study/'forecast_seal.json').read_text())
    local,richards=measurement_files(root)
    for p in (local,richards):
        if digest(p)!=seal['sources'][p.name]:
            raise ValueError('Experimental workbook changed')
    for filename,h in seal['files'].items():
        if digest(study/filename)!=h:
            raise ValueError('Forecast changed')
    with np.load(study/'local.npz') as b:
        targets,physical,whole=(b[k] for k in ('genes','paired','whole'))
    h,_=axes(richards,'Sheet1',1,1)
    rc=donor_columns(h)
    cols=[rc[d] for d in whole]
    y=recorded(read_allowed(richards,'Sheet1',{g:cols for g in targets},1,1),targets,cols)
    h,_=axes(local,'GBM5K_qBF',1,2)
    lc=donor_columns(h)
    cols=[lc[d] for d in physical]
    repeat=recorded(read_allowed(local,'GBM5K_qBF',{g:cols for g in targets},1,2),targets,cols)
    common=axis_map(whole,physical)
    assayed=y[common]
    finite=(np.isfinite(assayed)&np.isfinite(repeat)).all(0)
    agreement=rank_agreement(assayed[:,finite],repeat[:,finite])
    agreement.update(genes=int(finite.sum()),mae=float(np.nanmean(abs(assayed-repeat))))
    reports={}
    for name in seal['files']:
        with np.load(study/name) as b:
            forecast=b['forecast']
            cols=axis_map(targets,b['genes'])
            for label,rows,patients,measured in [('independent_pilot',np.arange(len(physical)),physical,assayed),
                ('within_screen_paired',len(physical)+common,physical,assayed),
                ('within_screen_all',len(physical)+np.arange(len(whole)),whole,y)]:
                bank={n:f[np.ix_(rows,np.arange(len(cols)))] for n,f in zip(b['methods'],forecast)}
                metrics=evaluate(measured[:,cols],bank,np.repeat('GSC',len(patients)))
                reports[name+'/'+label]=dict(metrics,patients=patients.tolist(),genes=len(cols))
    np.savez_compressed(study/'held.npz',genes=targets,paired=physical,whole=whole,richards=y,local_repeat=repeat)
    info=dict(seal_sha256=digest(study/'forecast_seal.json'),held_sha256=digest(study/'held.npz'),reference=agreement,panels=reports)
    (study/'scores.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','score'])
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    with threadpool_limits(3):
        (freeze if args.stage=='freeze' else score)(args.root)
