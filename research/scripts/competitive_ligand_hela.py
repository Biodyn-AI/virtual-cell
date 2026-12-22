"""Transfer ligand sorting and its donor-fitted gain to independently measured HeLa phospho-ERK."""
import argparse
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from competitive_ligand import CLOCKS,LINES,assay,normalize_to,project,shape
from hms48_source import digest
from lineage_clock import load,save


T=[0,1,8,40,90]
FILES={15:'730952d17363ae1e51fb2c5e0f65b1f8bb4dca20e6564f54e6a28c2052147021',
       24:'7cd8544b07795ca9d8f9406a7c031fff65fa3e0129515cc3955ade4db576a94d'}


def read_hela(raw,ligand):
    paths={n:raw/f'41594_2016_BFnsmb3218_MOESM{n}_ESM.xlsx' for n in FILES}
    for n,path in paths.items():
        if digest(path)!=FILES[n]:raise ValueError('Source workbook changed')
    # Separate source blocks for each ligand permit conditioning on EGF alone.
    book=load_workbook(paths[15],data_only=True,read_only=True)
    ws=book['Fig2f']
    start=36 if ligand=='EGF' else 51
    rows=list(ws.iter_rows(min_row=start,max_row=start+4,min_col=10,max_col=24,values_only=True))
    if any(r[0]!=t for r,t in zip(rows,T)):raise ValueError('Invalid HeLa timing labels')
    # Compute from band densities, independent of Excel's precalculated formula fields.
    reps=np.array([[r[j+1]/r[j+2] for r in rows] for j in (0,5,10)],float)
    # The original vehicle blot reports zero basal pERK; its reported ordinate is the pERK/ERK ratio itself.
    published=np.array([[r[j+4] for r in rows] for j in (0,5,10)],float)
    if not np.allclose(reps,published):raise ValueError('Source blot no longer uses the documented density ratio')
    obs={'antibody':reps};book.close()
    book=load_workbook(paths[24],data_only=True,read_only=True)
    ws=book['Supplementary Table 1']
    base=9 if ligand=='EGF' else 17
    for name,rowsite,sequence in [('ERK2',2553,'_VADPDHDHTGFLT(ph)EY(ph)VATR_'),('ERK1',2561,'_IADPEHDHTGFLT(ph)EY(ph)VATR_')]:
        paired=list(ws.iter_rows(min_row=rowsite,max_row=rowsite+1,max_col=base+8,values_only=True))
        if any(r[8]!=sequence for r in paired):
            raise ValueError('Expected dual activating phosphopeptide')
        first,duplicate=[np.asarray(r[base:base+8],float).reshape(4,2).T for r in paired]
        if not np.allclose(first,duplicate,equal_nan=True):
            raise ValueError('Two site rows for one peptide contain distinct quantifications')
        obs[name]=np.c_[np.zeros(2),first]
    book.close()
    return obs


def train_gain(raw,prior,score):
    ref=assay(raw/'PEtab_Kemmer2022.zip')
    grid=np.arange(101)/100.
    objectives=[];residuals=[]
    for line in LINES:
        pred=prior['Kemmer'][line]['ERK']['TGF']
        egf=shape([ref[line,'EGF','ERK'][t] for t in CLOCKS])
        actual=shape(score['Kemmer'][line]['ERK']['canonical_values'][1])
        dx=np.asarray(pred['EGF_plus_native'])-egf
        objectives.append([np.mean(abs(shape(egf+g*dx)[1:]-actual[1:])) for g in grid])
        residuals.append(actual-egf)
    avg=np.mean(objectives,axis=0)
    # Ties favor no correction. No HeLa outcome enters this one-parameter shrinkage.
    return float(grid[np.argmin(avg)]),np.interp(T,CLOCKS,np.mean(residuals,axis=0))


def freeze(raw,results):
    old=load(results/'competitive_ligand_forecasts.json.gz');scr=load(results/'competitive_ligand_scores.json.gz')
    gain,empirical=train_gain(raw,old,scr)
    native=load(results/'competitive_ligand_native_HeLa.json.gz')
    e=project(native,'EGF',100/6.2,'ERK',T);tgf=project(native,'TGF',100/5.55,'ERK',T)
    site=project(native,'TGF_site',100/5.55,'ERK',T)
    source_norm=shape(e);traffic=normalize_to(tgf,e);site_norm=normalize_to(site,e)
    native_residual=traffic-source_norm
    assays=read_hela(raw,'EGF');out={}
    for label,reps in assays.items():
        average=reps.mean(axis=0)
        if not np.isfinite(average).all():raise ValueError('Incomplete receiving EGF')
        egf=shape(average);amplitude=float(np.max(abs(average-average[0])))
        candidates={'no_response':np.zeros(5),'constant_step':np.array([0.,1.,1.,1.,1.]),
                    'same_stock_EGF':egf,'native_EGF':source_norm,'native_trafficking':traffic,
                    'native_site_trafficking':site_norm,'EGF_plus_native':egf+native_residual,
                    'EGF_plus_site_native':egf+site_norm-source_norm,'EGF_plus_shrunk_native':egf+gain*native_residual,
                    'EGF_plus_empirical':egf+empirical}
        out[label]={'forecasts':{k:v.tolist() for k,v in candidates.items()},'EGF_amplitude':amplitude,
                    'EGF_baseline':float(average[0]),'EGF_replicates':reps.tolist()}
    return {'gain':gain,'empirical_residual':empirical.tolist(),'times':T,'assays':out,'raw_sha256':FILES,
            'native_sha256':digest(results/'competitive_ligand_native_HeLa.json.gz')}


def score(raw,frozen):
    obs=read_hela(raw,'TGF')
    panels={}
    for name,reps in obs.items():
        if not np.isfinite(reps).all():raise ValueError('Incomplete TGF-alpha peptide or blot')
        arm=frozen['assays'][name];target=reps.mean(axis=0)
        est={}
        for method,values in arm['forecasts'].items():
            pred=np.asarray(values);profile=shape(pred)
            implied=arm['EGF_baseline']+arm['EGF_amplitude']*pred
            est[method]={'shape_mae':float(np.mean(abs(profile[1:]-shape(target)[1:]))),
                         'absolute_source_unit_mae':float(np.mean(abs(implied[1:]-target[1:]))),
                         'per_replicate_shape_mae':[float(np.mean(abs(profile[1:]-shape(r)[1:]))) for r in reps]}
        panels[name]={'TGF_replicates':reps.tolist(),'errors':est}
    return panels


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','score'))
    for x in ('raw','input','output'):p.add_argument(x,type=Path)
    a=p.parse_args()
    if a.stage=='score' and digest(a.input)!='121ac7b7d7245ad7557d8a4c1434d09e384cd0f50bbff88ba8641f36c31d5ff1':
        p.error('Expected the frozen HeLa forecasts')
    payload=freeze(a.raw,a.input) if a.stage=='freeze' else score(a.raw,load(a.input))
    save(a.output,payload)
