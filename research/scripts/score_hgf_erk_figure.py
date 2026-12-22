"""Measure the human MCF10A phospho-ERK/total-ERK doublets in Accornero Figure 1B."""
import argparse
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from score_flat90_transfer import read_json, require, save, sha, RESULTS

IMAGE_SHA = '732c137a53bca4386eac90eabdccb3454e3d8aa5915a3203d96eeeec20d53423'
FORECAST_SHA = '52242dac5ca7fecfa57d6e4d9343aab9baff22b45321f157c098733838790f00'
TIMES = (10,30,60)
CENTERS = {'EGF':(325,399,468),'HGF':(539,609,678)}
# Printed image rows enclose both isoforms. All bounds are half-open and the
# local film backgrounds come from within the same printed antibody strip.
WINDOWS = {'phospho':((920,965),((908,919),(967,978))),
           'total':((1018,1071),((1004,1015),(1073,1084)))}


def lane_signal(image,center,half_width,band,background,metric):
    left,right=center-half_width,center+half_width
    data=image[band[0]:band[1],left:right].astype(float)
    require(data.size>0 and data.shape==(band[1]-band[0],2*half_width),'Invalid lane coordinates')
    edges=[np.median(image[y0:y1,left:right],axis=0) for y0,y1 in background]
    positions=[(y0+y1-1)/2 for y0,y1 in background]
    y=(np.arange(*band)-positions[0])/(positions[1]-positions[0])
    baseline=edges[0]+y[:,None]*(edges[1]-edges[0])
    if metric=='difference':
        adjusted=baseline-data
    elif metric=='density':
        adjusted=np.log((baseline+1.)/(data+1.))
    else:
        raise ValueError('Unknown film intensity transformation')
    signal=float(adjusted.sum())
    require(signal>0,'Nonpositive background-corrected doublet signal')
    return dict(integrated_signal=signal,floor_fraction=float(np.mean(data<=5)),
                very_dark_fraction=float(np.mean(data<=15)),pixels=int(data.size))


def ligand_contrasts(lanes):
    contrasts={}
    for clock,hgf in lanes['HGF'].items():
        egf=lanes['EGF'][clock]
        contrasts[clock]=log2((hgf['phospho']/hgf['total'])/(egf['phospho']/egf['total']))
    return contrasts


def extract(image,half_width,dx,margin,metric):
    records={};lanes={}
    for ligand,centers in CENTERS.items():
        records[ligand]={};lanes[ligand]={}
        for clock,center in zip(TIMES,centers):
            records[ligand][clock]={}
            for name,(band,background) in WINDOWS.items():
                window=(band[0]+margin,band[1]-margin)
                records[ligand][clock][name]=lane_signal(image,center+dx,half_width,window,background,metric)
            lanes[ligand][clock]={name:v['integrated_signal'] for name,v in records[ligand][clock].items()}
    return ligand_contrasts(lanes),records


def measure(path,forecast_path):
    require(sha(path)==IMAGE_SHA and sha(forecast_path)==FORECAST_SHA,'Changed acute source or locked forecast')
    with Image.open(path) as jpg:
        require(jpg.size==(724,2081),'Reprocessed figure dimensions')
        image=np.asarray(jpg.convert('L'))
    primary,records=extract(image,26,0,0,'difference')
    variants={}
    for width in (22,26,30):
        for dx in (-3,0,3):
            for margin in (-2,0,2):
                for metric in ('difference','density'):
                    key=f'half_width{width}_shift{dx}_margin{margin}_{metric}'
                    variants[key]=extract(image,width,dx,margin,metric)[0]
    forecast=read_json(forecast_path)
    require(forecast['minutes']==[0,*TIMES] and forecast['withdrawal_hours']==24 and forecast['nominal_ng_ml']==20,
            'Unexpected acute ligand protocol')
    predictions={'equal_ligands':dict.fromkeys(TIMES,0.)}
    for arm in ('HGF_nominal','HGF_fitted'):
        p=forecast['pools'][arm]['phospho_fraction']
        egf=forecast['pools']['EGF']['phospho_fraction']
        predictions[arm]={t:log2(p[i]/egf[i]) for i,t in enumerate(forecast['minutes']) if t}
    scores={}
    for arm,p in predictions.items():
        errors=[mean(abs(obs[t]-p[t]) for t in TIMES) for obs in variants.values()]
        scores[arm]=dict(mae=mean(abs(primary[t]-p[t]) for t in TIMES),
                         range_over_extraction=[min(errors),max(errors)],
                         sign_matches=sum((primary[t]>0)==(p[t]>0) and p[t]!=0 for t in TIMES))
    return dict(image_sha256=IMAGE_SHA,forecast_sha256=FORECAST_SHA,scorer_sha256=sha(Path(__file__)),
                clock_minutes=list(TIMES),lane_centers=CENTERS,vertical_windows=WINDOWS,
                primary_log2_HGF_vs_EGF=primary,primary_doublets=records,variants=variants,
                prediction_log2=predictions,scores=scores)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('image',type=Path);cli.add_argument('forecast',type=Path)
    args=cli.parse_args()
    save(RESULTS/'accornero_hgf_erk_figure1b.json',measure(args.image,args.forecast))
