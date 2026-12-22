"""Forecast a new culture's low-dose kinase reporters from high dose and a previous acquisition."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from acute_reporter_transfer import MARKERS

TRAIN=(3,4,6)
HOLD=(8.5,10,12,16,20,24)


def candidates(recipient_high, recipient_low_early, donor_high, donor_low, hour):
    """Transfer the previous acquisition's low-high gap, adjusting for the receiving culture."""
    gaps=[recipient_low_early[t]-recipient_high[t] for t in TRAIN]
    offsets=[(recipient_low_early[t]-recipient_high[t])-(donor_low[t]-donor_high[t]) for t in TRAIN]
    donor_gap=donor_low[hour]-donor_high[hour]
    local=recipient_high[hour]+median(gaps)
    calibrated=recipient_high[hour]+donor_gap+median(offsets)
    return {'no_change':0.,'receiver_high':recipient_high[hour], 'last_low':recipient_low_early[6],
            'donor_low':donor_low[hour], 'donor_gap':recipient_high[hour]+donor_gap,
            'receiver_gap':local, 'donor_low_shape':donor_low[hour]+median(recipient_low_early[t]-donor_low[t] for t in TRAIN),
            'calibrated_donor_gap':calibrated, 'half_gap_drift':(local+calibrated)/2}


def series(directory, acquisition, dose, marker, hours):
    # Only numeric columns on the requested side of the training cut are parsed.
    indices=[*range(5),*(4+round(4*t) for t in hours)]
    tracks=np.vstack([np.genfromtxt(directory/'reporters'/dose/acquisition/fate/(marker+'Ratio.csv'),
                                   delimiter=',',usecols=indices) for fate in ('divided','undivided')])
    baseline=np.median(tracks[:,:5],axis=1)
    medians,counts={},{}
    for i,t in enumerate(hours):
        y=tracks[:,5+i]
        keep=np.isfinite(y)&np.isfinite(baseline)&(y>0)&(baseline>0)
        medians[t]=float(np.median(np.log2(y[keep]/baseline[keep])))
        counts[t]=int(keep.sum())
    return medians,counts


def freeze(directory):
    rows=[]
    for marker in MARKERS:
        rh,_=series(directory,'figs3','high_dose',marker,TRAIN+HOLD)
        rl,_=series(directory,'figs3','low_dose',marker,TRAIN)
        dh,_=series(directory,'fig2','high_dose',marker,TRAIN+HOLD)
        dl,_=series(directory,'fig2','low_dose',marker,TRAIN+HOLD)
        for t in HOLD:
            rows.append(dict(marker=marker,hour=t,predictions=candidates(rh,rl,dh,dl,t)))
    return rows


def score(directory,forecast):
    rows=json.loads(forecast.read_text())
    for marker in MARKERS:
        target,counts=series(directory,'figs3','low_dose',marker,HOLD)
        for row in rows:
            if row['marker']==marker:
                row['observed'],row['tracks']=target[row['hour']],counts[row['hour']]
    markers={marker:{m:mean(abs(r['observed']-r['predictions'][m]) for r in rows if r['marker']==marker)
                     for m in rows[0]['predictions']} for marker in MARKERS}
    return {'rows':rows,'by_marker_MAE':markers,'MAE':{m:mean(v[m] for v in markers.values()) for m in rows[0]['predictions']},
            'forecast_sha256':hashlib.sha256(forecast.read_bytes()).hexdigest()}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','score'))
    cli.add_argument('directory',type=Path)
    cli.add_argument('forecast',type=Path,nargs='?')
    args=cli.parse_args()
    if args.command=='score' and not args.forecast:cli.error('Supply frozen predictions for scoring')
    report=freeze(args.directory) if args.command=='freeze' else score(args.directory,args.forecast)
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
