"""Read calibrated withdrawal measurements from two archived MCF10A qPCR figures."""
import argparse
from collections import defaultdict
import csv
import gzip
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from cross_line_withdrawal import read, save, hash_file
from predict_tgfb_withdrawal import measured_response
from withdrawal_order import predict

GROUPS=[
    ('CCNA1 FRMD4B COBLL1 FZD8 MAP3K9 DSC3 CD83 FAM117A FOXO1 PKP2 BTC CDS1 FAM60A MAP7 CREG1 C6ORF141 RAVER2 MARK1 FKBP4 CGB7 LIPG TC2N',195,885,675,1106),
    ('NEFL SHISA2 ZNF232 PUS3 H2AFY2 CBX4 IQSEC2 CDH2',905,1180,675,1104),
    ('THOC6 LRRC8D CDK4 CD70 PIH1D1 ILKAP TMEM181 KDELR3',1213,1500,675,1103),
    ('PYCARD MED30 CCND2 SEC11C AP1S1 SFXN1 PDRG1 SYMPK PFKP',1534,1845,673,1102)
]


def bar_heights(mask,left,right,baseline,width):
    active=np.flatnonzero(mask[baseline-3,left:right])+left
    segments=np.split(active,np.flatnonzero(np.diff(active)>1)+1)
    heights=[]
    for columns in segments:
        if len(columns)<5:
            continue
        rows=mask[:baseline,columns].mean(axis=1)>=width
        y=baseline-3
        while y>=0 and rows[y]:
            y-=1
        heights.append(baseline-1-y)
    return heights


def taube(image,width):
    r,g,b=image.transpose(2,0,1)
    blue=(r<90)&(g<90)&(b>160)
    gray=np.max(np.abs(image-[160,160,164]),axis=2)<24
    black=image.max(axis=2)<70
    measured={}
    for names,x0,x1,y0,y1 in GROUPS:
        genes=names.split()
        bars=[bar_heights(c,x0,x1,y,width) for c,y in ((black,y0),(blue,y0),(blue,y1),(gray,y1))]
        if any(len(v)!=len(genes) or min(v)<=0 for v in bars):
            raise ValueError('Unexpected main-figure bars')
        for symbol,(base,induced,induced_ref,recovered) in zip(genes,zip(*bars)):
            change=log2(recovered/induced_ref)
            # CDH2 in panel B crosses a broken scale, which makes a single bar-height ratio invalid.
            start=None if symbol=='CDH2' else log2(induced/base)
            measured[symbol]={'induction':start,'change':change,'recovery':None if start is None else start+change,
                              'bar_heights':[base,induced,induced_ref,recovered]}
    return measured


def houston(image,trim):
    xpositions=[179,255,331,406,519,632,745]
    r,g,b=image.transpose(2,0,1)
    masks={'FN1':(r-g>95)&(r-b>90), 'VIM':(g-r>40)&(g-b>65), 'CDH1':(b-r>40)&(b-g>35)}
    series={}
    for gene,mask in masks.items():
        ordinates=[[] for _ in xpositions]
        for i,(a,b) in enumerate(zip(xpositions,xpositions[1:])):
            xx,yy=[],[]
            for x in range(round(a+(b-a)*trim),round(b-(b-a)*trim)+1):
                ys=np.flatnonzero(mask[95:520,x])+95
                if len(ys) and ys.max()-ys.min()<10:
                    xx.append(x)
                    yy.append(np.median(ys))
            if len(xx)<8:
                raise ValueError('Insufficient unoccluded line points')
            line=np.polyfit(xx,yy,1)
            for idx in (i,i+1):
                ordinates[idx].append(float(np.polyval(line,xpositions[idx])))
        centers=np.array([mean(v) for v in ordinates])
        # 1, 10 and 100 ticks center near rows 313.5, 207.5 and 101.5 respectively.
        logs=(313.5-centers)*log2(10)/106.
        series[gene]={'log2':logs.tolist(),'center_y':centers.tolist(),'center_x':xpositions}
    return series


def score(fit,directory,annotation):
    indices={g:i for i,g in enumerate(fit['genes'])}
    aliases=defaultdict(set)
    with gzip.open(annotation,'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['status']=='Approved':
                for old in [row['symbol'],*row['prev_symbol'].split('|')]:
                    if old:
                        aliases[old.upper()].add(row['symbol'])
    sources={'Taube-F5-000.png':'0fda7264b681d10f559aa85a49b9584f874ade298d0509d61765df32aa4a2642',
             'Houston-S3D-360.png':'c2826e2a04cb8c9beb23e014962799f7ab6a53fc1fc281aa376a7fee391d6437'}
    for name,digest in sources.items():
        if hash_file(directory/name)!=digest:
            raise ValueError('Changed calibrated figure')
    ta=np.asarray(Image.open(directory/'Taube-F5-000.png').convert('RGB'),dtype=int)
    hou=np.asarray(Image.open(directory/'Houston-S3D-360.png').convert('RGB'),dtype=int)
    observed=taube(ta,.65)
    lines=houston(hou,.25)
    forecasts={d:predict(fit,6,d) for d in (0,3,6,9,10)}
    summary={}
    def evaluate(rows,reference):
        stored={}
        for g,day,category,value,initial in rows:
            if value is None:
                continue
            resolved=aliases.get(g.upper(),set())
            if len(resolved)!=1 or next(iter(resolved)) not in indices:
                continue
            symbol=next(iter(resolved))
            idx=indices[symbol]
            ref=indices[reference] if reference else None
            pred={}
            for m,vals in forecasts[day].items():
                y=vals[idx]-(vals[ref] if reference else 0)
                if category=='change':
                    init=forecasts[0][m]
                    y-=init[idx]-(init[ref] if reference else 0)
                pred[m]=float(y)
            if initial is not None and day:
                cond=measured_response(initial,day,2)
                pred['observed_start_two_day']=cond-initial if category=='change' else cond
            stored.setdefault(category,{}).setdefault(day,{})[symbol]={'observed':value,'predicted':pred}
        scores={}
        for category,days in stored.items():
            methods=set.intersection(*(set(r['predicted']) for tab in days.values() for r in tab.values()))
            scores[category]={m:mean(mean(abs(r['observed']-r['predicted'][m]) for r in tab.values()) for tab in days.values()) for m in methods}
        return {'scores':scores,'records':stored}
    rows=[]
    for g,r in observed.items():
        rows.extend([(g,0,'induction',r['induction'],None),(g,10,'change',r['change'],r['induction']),
                     (g,10,'recovery',r['recovery'],r['induction'])])
    summary['Taube2017']=evaluate(rows,'GAPDH')
    summary['Taube2017_without_reference_adjustment']=evaluate(rows,None)
    rows=[]
    for g,r in lines.items():
        start=r['log2'][3]
        rows.append((g,0,'induction',start,None))
        for i,d in enumerate((3,6,9),4):
            val=r['log2'][i]
            rows.extend([(g,d,'recovery',val,start),(g,d,'change',val-start,start)])
    summary['Houston2025']=evaluate(rows,None)
    return {'assays':summary,'bar_readings':observed,'houston_graph':lines,'source_sha256':sources,
            'bar_sensitivity_max_log2':max(abs(v['change']-observed[g]['change']) for width in (.55,.75)
                                           for g,v in taube(ta,width).items()),
            'line_sensitivity_max_log2':max(abs(v-l) for trim in (.2,.3) for g,r in houston(hou,trim).items()
                                            for v,l in zip(r['log2'],lines[g]['log2']))}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fit',type=Path)
    cli.add_argument('directory',type=Path)
    cli.add_argument('annotation',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    save(args.output,dict(fit_sha256=hash_file(args.fit),**score(read(args.fit),args.directory,args.annotation)))
