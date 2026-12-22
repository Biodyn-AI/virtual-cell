"""Recover Figure 6 point centers from published line segments when overlapping error bars share an abscissa."""
import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image
from score_lyashenko_hgf import BACKGROUNDS, SHOTS, SOURCE_HASHES, compare_switch, forecasts
from score_flat90_transfer import RESULTS, read_json, require, save, sha

TRACE_X={'HGF':[82,146,210,274,338], 'E':[479,561,644,726]}
PRIMARY=RESULTS/'lyashenko_akt_independent_transfer.json.gz'


def recover_curve(frame, bg, shot, centers):
    r,g,b=np.moveaxis(frame.astype(np.int16),2,0)
    dominant=np.minimum(b-r,b-g) if shot=='E' else np.minimum(r-b,r-g)
    def segments(threshold, margin):
        # Between error bars the original figure joins adjacent point estimates using straight lines.
        # Read the columns in the interior only and extrapolate each printed segment to its two ends.
        mask=dominant>threshold
        left,right=(71,228) if bg=='HGF' else (467,624)
        mask[193:248,left:right+1]=False
        runs=[[] for _ in centers]
        for j,(lo,hi) in enumerate(zip(centers,centers[1:])):
            xs=[]; ys=[]
            for x in range(lo+margin,hi-margin+1):
                rows=np.flatnonzero(mask[31:255,x])+31
                if len(rows):
                    xs.append(x);ys.append(median(rows))
            require(len(xs)>.5*(hi-lo-2*margin),'Too few coloured interior pixels for a line')
            slope,intercept=map(float,np.polyfit(xs,ys,1))
            require(max(abs(slope*x+intercept-y) for x,y in zip(xs,ys))<=2.5,
                    'Visible line deviates from a linear connecting segment')
            runs[j].append(slope*lo+intercept);runs[j+1].append(slope*hi+intercept)
        return runs
    runs=segments(40,8)
    variations=[segments(th,margin) for th in (25,40,65) for margin in (6,9,12)]
    estimates=[]
    for j,(x,adjacent) in enumerate(zip(centers,runs)):
        y=mean(adjacent);height=(255-y)/203
        bounds=[(255-q)/203 for alt in variations for q in alt[j]]
        # Every first dose has both colours superimposed and a single common point;
        # the individual SD bars at those abscissas cannot be assigned uniquely.
        sd=None;extents=None
        if j:
            nearby=np.where((dominant[31:255,x-2:x+3]>40).any(axis=1))[0]+31
            if len(nearby):
                lower,upper=int(nearby.min()),int(nearby.max())
                if upper-lower>=4 and abs((upper+lower)/2-y)<=2.5:
                    sd=(upper-lower)/(2*203);extents=[lower,upper]
        estimates.append(dict(mean=height,pixel_y=y,low=min(bounds),high=max(bounds),
                              adjacent_line_disagreement_px=max(adjacent)-min(adjacent),supplied_graphical_sd=sd,
                              vertical_extent_px=extents))
    return estimates


def audit(source):
    require(sha(source)==SOURCE_HASHES['elife-50342-fig6.jpg'],'Source figure changed')
    primary=read_json(PRIMARY)
    frame=np.array(Image.open(source).convert('RGB'))
    points={bg:{s:recover_curve(frame,bg,s,TRACE_X[bg]) for s in SHOTS} for bg in BACKGROUNDS}
    comparisons={};digitization={}
    for arm,path in forecasts().items():
        cell=read_json(path)
        comparisons[arm]={f'{retain}_{scope}_{meaning}':compare_switch(cell,points,retain,i,meaning)
                          for retain in (.5,.75,1.) for scope,i in [('certain',0),('inclusive',1)]
                          for meaning in ('added','final')}
        rows=comparisons[arm]['0.75_certain_added']['curves'];mean_intervals=[]
        for bg,shot in [('HGF','E'),('E','HGF')]:
            p=points[bg][shot];reference=p[0];intervals=[]
            for j,expected in enumerate(rows[bg][shot]['predicted'][1:],1):
                lo=p[j]['low']/reference['high'];hi=p[j]['high']/reference['low']
                intervals.append((max(0,lo-expected,expected-hi),max(abs(hi-expected),abs(lo-expected))))
            mean_intervals.append([mean(i[k] for i in intervals) for k in (0,1)])
        digitization[arm]=[mean(i[k] for i in mean_intervals) for k in (0,1)]
    return dict(points=points,comparisons=comparisons,point_extraction_heterologous_mae_range=digitization,
                joint_freeze_sha256=primary['seal_sha256'],sealed_primary_score_sha256=sha(PRIMARY),image_sha256=sha(source),
                code_sha256=sha(Path(__file__)),abscissa=TRACE_X,
                scope='Post-score readout correction for overprinted anchor bars. Same doses, molecular predictions and scoring conventions.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('figure',type=Path)
    dest=RESULTS/'lyashenko_akt_figure_readout_audit.json.gz';save(dest,audit(cli.parse_args().figure));print(sha(dest))
