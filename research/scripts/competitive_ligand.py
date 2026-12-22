"""Seal BTC and TGF-alpha forecasts using receptor sorting and external donor assays."""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from competitive_erbb_imoto import MINUTES
from competitive_erbb_kemmer import ZIP_SHA, member
from hms48_source import digest
from lineage_clock import load, save


LINES=('MCF7','T47D')
MARKERS=('ERK','AKT_T308')
TARGETS=('BTC','TGF')
CLOCKS=[0,5,10,20,40,90]


def shape(curves):
    values=np.asarray(curves,dtype=float)
    centered=values-values[..., :1]
    peak=np.max(abs(centered),axis=-1,keepdims=True)
    return np.divide(centered,peak,out=np.zeros_like(centered),where=peak>1.e-12)


def on_clock(values,old,new):
    return np.interp(new,old,values)


def assay(path,all_ligands=False):
    if digest(path)!=ZIP_SHA:
        raise ValueError('Unexpected PEtab archive')
    with ZipFile(path) as archive:
        measurements=csv.DictReader(io.StringIO(member(archive,'measurementData')),delimiter='\t')
        records=defaultdict(dict)
        labels=('BTC','TGF') if all_ligands else ('EGF',)
        for r in measurements:
            for line in LINES:
                for ligand in labels:
                    if r['simulationConditionId']!=f'no_inhibitor_{line}_{ligand}':
                        continue
                    if r['observableId'] not in ('pERK_obs','pAKT_obs'):
                        continue
                    marker='ERK' if r['observableId']=='pERK_obs' else 'AKT_T308'
                    t=float(r['time'])-60.
                    if t>=0:
                        records[(line,ligand,marker)][t]=float(r['measurement'])
    return records


def niepel(raw,study,held):
    import xlrd
    ident='20140' if study=='ELISA' else '20138'
    tab=xlrd.open_workbook(raw/f'hms{ident}.xls').sheet_by_name('Data')
    header=tab.row_values(0); col=header.index('Cell Line')
    controls=defaultdict(list); values=defaultdict(list)
    for i in range(1,tab.nrows):
        line=tab.cell_value(i,col); dose=tab.cell_value(i,7)
        ligand=tab.cell_value(i,19 if study=='ELISA' else 16)
        if line in LINES and ligand=='BTC' and not held:
            continue
        if ligand not in ('','BTC','EGF','HRG') or dose not in (0,1,100):
            continue
        if study=='ELISA':
            for marker,start,ctl in [('ERK',12,16),('AKT_S473',9,15)]:
                if not ligand and dose==0:
                    val=tab.cell_value(i,ctl)
                    if isinstance(val,float) and val>0:controls[line,marker].append(val)
                elif ligand:
                    for time,j in zip((10,30,90),range(start,start+3)):
                        val=tab.cell_value(i,j)
                        if isinstance(val,float) and val>0: values[line,ligand,dose,marker,time].append(val)
        else:
            marker={'pAkt':'AKT_S473','pErk':'ERK'}.get(tab.cell_value(i,11))
            val=tab.cell_value(i,12);time=tab.cell_value(i,9)
            if not marker or not isinstance(val,float) or val<=0:continue
            if not ligand and dose==0:controls[line,marker].append(val)
            elif ligand and time in (10,30,90):values[line,ligand,dose,marker,time].append(val)
    out={}
    for (line,ligand,dose,marker,time),reps in values.items():
        baseline=controls[line,marker]
        if baseline:out[line,ligand,dose,marker,time]=float(np.mean(reps)/np.mean(baseline)-1.)
    return out


def donor_series(values,ligand,ngdose,marker,clocks):
    cells={k[0] for k in values if k[0] not in LINES}
    means=[]
    for dose in (1,100):
        per_clock=[]
        for time in (10,30,90):
            xs=[values[c,ligand,dose,marker,time] for c in sorted(cells) if (c,ligand,dose,marker,time) in values]
            if len(xs)<8:raise ValueError('Insufficient independent donor stocks')
            per_clock.append(np.mean(xs))
        means.append(np.r_[0.,per_clock])
    w=np.clip(np.log10(ngdose)/2.,0.,1.)
    return on_clock((1-w)*means[0]+w*means[1],[0,10,30,90],clocks)


def project(native,ligand,dose,marker,times,limit=False):
    return on_clock(native['curves'][f'{ligand}_{dose:.6f}'+('_limit' if limit else '')][MARKERS.index(marker)],
                    native['minutes'],times)


def normalize_to(curve,ref):
    peak=np.max(abs(ref))
    return np.asarray(curve)/peak if peak>1e-12 else np.zeros_like(curve)


def conditioned(observed,source_ligand,source_egf):
    return shape(observed)+normalize_to(source_ligand-source_egf,source_egf)


def freeze(raw,simulation,author):
    from competitive_erbb_petab import one
    egf=assay(raw/'PEtab_Kemmer2022.zip')
    panels={}; hms={}
    donor=niepel(raw,'ELISA',False)
    native={line:load(simulation/f'competitive_ligand_native_{line}.json.gz') for line in LINES}
    for line in LINES:
        members=author/('members' if line=='MCF7' else 'extension')
        ensemble=np.mean([json.loads((members/f'{line}-{i}.json').read_text())['doses']['5'] for i in range(1,31)],axis=0)
        panels[line]={}
        for mi,marker in enumerate(MARKERS):
            N=native[line]; source=project(N,'EGF',5.,marker,CLOCKS)
            observed=np.array([egf[line,'EGF',marker][t] for t in CLOCKS])
            other=one([c for c in LINES if c!=line])
            mean_egf=np.mean([shape(observed),shape([egf[other,'EGF',marker][t] for t in CLOCKS])],axis=0)
            hmarker='ERK' if marker=='ERK' else 'AKT_S473'
            dose_egf=donor_series(donor,'EGF',31.,hmarker,CLOCKS)
            mechanisms={}
            for lig in TARGETS:
                curve=project(N,lig,5.,marker,CLOCKS)
                target=donor_series(donor,'BTC' if lig=='BTC' else 'EGF',47.5 if lig=='BTC' else 31.,hmarker,CLOCKS)
                methods={'no_response':np.zeros(len(CLOCKS)),'constant_step':np.r_[0.,np.ones(len(CLOCKS)-1)],
                         'same_stock_EGF':shape(observed),'cell_mean_EGF':mean_egf,
                         'Imoto_EGF':shape(on_clock(ensemble[0,mi],MINUTES,CLOCKS)),
                         'Imoto_EGF_HRG_mean':np.mean([shape(on_clock(row[mi],MINUTES,CLOCKS)) for row in ensemble],axis=0),
                         'native_EGF':normalize_to(source,source),'native_trafficking':normalize_to(curve,source),
                         'native_limit':normalize_to(project(N,lig,5.,marker,CLOCKS,True),source),
                         'EGF_plus_native':conditioned(observed,curve,source),'HMS_ligand_dose_mean':normalize_to(target,dose_egf),
                         'EGF_plus_HMS':conditioned(observed,target,dose_egf)}
                mechanisms[lig]={k:np.asarray(v).tolist() for k,v in methods.items()}
            panels[line][marker]=mechanisms
    for study in ('ELISA','microscopy'):
        values=donor if study=='ELISA' else niepel(raw,study,False)
        hms[study]={}
        for line in LINES:
            hms[study][line]={}
            for ng in (1,100):
                clock=[0,10,30,90]
                prior=donor_series(values,'BTC',ng,'ERK',clock)
                donor_E=donor_series(values,'EGF',ng,'ERK',clock)
                ref=project(native[line],'EGF',ng/6.2,'ERK',clock)
                response=project(native[line],'BTC',ng/9.5,'ERK',clock)
                raw_E=values
                if any((line,'EGF',ng,'ERK',t) not in raw_E for t in clock[1:]):continue
                observed=np.r_[0.,[raw_E[line,'EGF',ng,'ERK',t] for t in clock[1:]]]
                methods={'native_EGF':ref,'native_trafficking':response,'no_response':np.zeros(4),
                         'constant_step':[0.,1.,1.,1.],'same_stock_EGF':observed,'HMS_donor_mean':prior,
                         'EGF_plus_HMS':conditioned(observed,prior,donor_E),'EGF_plus_native':conditioned(observed,response,ref)}
                hms[study][line][str(ng)]={k:np.asarray(v).tolist() for k,v in methods.items()}
    clocks=list(range(181)); N=native['MCF7']
    external={}
    for lig,dose in [('BTC',15.),('TGF',25.)]:
        ref=project(N,'EGF',dose,'ERK',clocks)
        external[lig]={'native_EGF':ref.tolist(),'native_trafficking':project(N,lig,dose,'ERK',clocks).tolist(),
                      'constant_step':np.r_[0.,np.ones(180)].tolist()}
    return {'Kemmer':panels,'Niepel':hms,'Freed':external,'minutes':CLOCKS,
            'native_sha256':{c:digest(simulation/f'competitive_ligand_native_{c}.json.gz') for c in LINES}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','simulations','imoto','output'):p.add_argument(k,type=Path)
    a=p.parse_args();save(a.output,freeze(a.raw,a.simulations,a.imoto))
