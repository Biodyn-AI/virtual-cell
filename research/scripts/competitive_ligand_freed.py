"""Digitize the dual-pERK and matched Grb2 lanes of an independent MCF7 experiment."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from competitive_ligand_score import LOCK
from hms48_source import digest
from lineage_clock import load,save


SHA='01af6ba5d18bf22cd1385363ad1c7b4edafc2c2b411264fcf103d34559170a6e'
T=[0,5,20,45,60,90]
# Coordinates use the original publisher figure displayed at a width of 710 units.
# The first interval contains both pERK bands. Each group has its own Grb2 loading strip.
LANES={'EGF':((113.,129.),(136.,149.)), 'BTC':((252.,270.),(277.,290.)),
       'TGF':((351.,368.),(375.,388.))}
CENTERS=[547.,570.,593.,616.,640.,663.]


def band(image,x,interval,width,metric):
    scale=image.shape[1]/710.
    y0,y1=interval
    rect=image[round(scale*y0):round(scale*y1),round(scale*(x-width)):round(scale*(x+width))]
    # A lane-specific upper percentile estimates its local unexposed background.
    white=np.quantile(rect,.95)
    if metric=='density':
        corrected=np.maximum(0.,np.log((white+1.)/(rect+1.)))
    else:
        corrected=np.maximum(0.,white-rect)
    return float(corrected.sum()),float(np.mean(rect<3.))


def anchor(a):
    a=np.asarray(a)-a[0]
    if a[1]<=0:raise ValueError('The five-minute band has no signal')
    return a/a[1]


def score(raw,locked):
    path=raw/'competitive_ligand_Freed_publisher.jpg'
    if digest(path)!=SHA:raise ValueError('Unexpected publisher image')
    image=np.asarray(Image.open(path).convert('L'),dtype=float)
    if image.shape!=(2515,2860):raise ValueError('Changed source image dimensions')
    outputs={}
    for metric in ('darkness','density'):
        for width in (7.,9.):
            lanes={}
            for ligand,(signal,loading) in LANES.items():
                raw_signal=np.array([band(image,x,signal,width,metric) for x in CENTERS])
                reference=np.array([band(image,x,loading,width,metric)[0] for x in CENTERS])
                lanes[ligand]={'registered':anchor(raw_signal[:,0]/reference).tolist(),
                               'loading':reference.tolist(),'raw_signal':raw_signal[:,0].tolist(),
                               'near_black_fraction':raw_signal[:,1].tolist()}
            err={}
            for lig in ('BTC','TGF'):
                measured=np.asarray(lanes[lig]['registered'])
                candidates={m:anchor(np.asarray(v)[T]) for m,v in locked['Freed'][lig].items()}
                candidates['measured_Freed_EGF']=np.array(lanes['EGF']['registered'])
                err[lig]={k:float(np.mean(abs(v[2:]-measured[2:]))) for k,v in candidates.items()}
            outputs[f'{metric}_{width}']={'lanes':lanes,'late_mae':err}
    return {'figure_sha256':SHA,'forecast_sha256':LOCK,'times':T,'readings':outputs}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('raw','frozen','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if digest(a.frozen)!=LOCK:p.error('Unexpected forecast registration')
    save(a.output,score(a.raw,load(a.frozen)))
