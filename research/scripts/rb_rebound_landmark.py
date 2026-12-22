"""Audit the colored positive component in printed peak slices using explicit nuisance colors."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from hms48_source import digest
from lineage_clock import save
from rb_rebound_figures import HAFNER, PEAKS, BASE_END_X, BASE_END_Y, DOSES, DRUGS
from rb_rebound_model import activation

# PDX12-58 diploid/tetraploid apexes in the right-hand column of the original figure.
# Coordinates were read on a 900-pixel-wide preview. Determine each apex again at native resolution.
PDX = [
    [[677,698,718,740,760],[128,110,98,81,70],[735,757,777,799,819],[198,185,171,158,144]],
    [[677,695,717,740,760],[421,412,399,384,372],[734,755,777,798,820],[498,485,471,455,441]],
]


def color_estimates(ids):
    # A column ordered from apex to baseline has a negative upper and a positive lower region.
    # At each possible boundary, count fill pixels on the wrong side. Center flat optima.
    valid = ids >= 0
    n = valid.sum()
    if not n:
        raise ValueError('Slice has no identifiable fill')
    pos = (ids == 1).sum()
    positive_cost = np.r_[0,np.cumsum((ids==1).sum(axis=1))]
    negative_cost = np.r_[0,np.cumsum((ids==0).sum(axis=1))]
    cost = positive_cost + negative_cost[-1] - negative_cost
    cut = np.median(np.flatnonzero(cost==cost.min()))
    return dict(fill=float(pos/n), ordered=float(1.-cut/len(ids)), coverage=float(n/ids.size),
                low=float(pos/ids.size), high=float((pos+ids.size-n)/ids.size),
                disorder=float(cost.min()/n))


def apex(image,x,y):
    points = image[y-9:y+10,x-7:x+8].max(axis=2)<75
    ys,xs = np.nonzero(points)
    if not len(ys):
        raise ValueError(f'No contour near {(x,y)}')
    return x-7+int(np.median(xs[ys==ys.min()])),y-9+ys.min()


def strip(image,x,y,baseline,palette,dx,dy,radius):
    left = x+dx-3
    # Use the projected baseline at the middle pixel. Over this seven-pixel window
    # its inclination contributes about one pixel, covered by the baseline perturbation.
    pixels = image[y+2:int(baseline+.345*dx+dy)-2,left:left+7].astype(float)
    if len(pixels)<2:
        return None
    distances = np.linalg.norm(pixels[:,:,None,:]-palette[None,None,:,:],axis=-1)
    ids = distances.argmin(axis=2)
    ids[(ids>=2) | (distances.min(axis=2)>radius)] = -1
    return color_estimates(ids) if (ids>=0).any() else None


def audit(path):
    if digest(path)!=HAFNER:
        raise ValueError('Unexpected panel')
    im = np.asarray(Image.open(path).convert('RGB'))
    table = {}
    variants = list(product((-3,0,3),(-3,0,3),(30,55,75)))
    for j,drug in enumerate(DRUGS):
        for col in range(3 if j<2 else 2):
            for phase,offset in [('G1',0),('G2',2)]:
                if col<2:
                    xs,ys=PEAKS[j][col][offset:offset+2]
                else:
                    xs,ys=np.rint(np.array(PDX[j][offset:offset+2])*im.shape[1]/900).astype(int)
                for i,dose in enumerate(DOSES):
                    idx=0 if dose==0 else j+1
                    fills = im[1854,[[465,520,580,645][idx],[1080,1140,1200,1255][idx]]]
                    palette = np.asarray([*fills,[255,255,255],[0,0,0]],float)
                    x,y=apex(im,xs[i],ys[i])
                    # Third column has a distinct left x origin; measured lower-axis ends
                    # are 605 preview pixels to the right of the first column on the two PDX rows.
                    origin=[0,608,1196][col]
                    base = BASE_END_Y[i]+[0,584,1163][j]+[0,2,3][col]+.345*(x-BASE_END_X[i]-origin)
                    row = {f'{dx},{dy},{r}':strip(im,x,y,base,palette,dx,dy,r) for dx,dy,r in variants}
                    table[f'{drug}:{col}:{phase}:{dose}']=row
    sensitivity={}
    for phase in ('G1','G2'):
        metrics=[]
        for params in variants:
            key=','.join(map(str,params))
            for estimator in ('fill','ordered'):
                def values(drug,col):
                    return np.array([table[f'{drug}:{col}:{phase}:{d}'][key][estimator] for d in DOSES])
                a,b=values('Palbociclib',0),values('Palbociclib',1)
                peer=values('Ribociclib',1)
                metrics.append(dict(params=key,estimator=estimator,
                      persistence_mae=float(abs(a[:-1]-b[:-1]).mean()),
                      sister_drug_mae=float(abs(peer[:-1]-b[:-1]).mean()),
                      recovery=float(activation(a[:-1],b[:-1],b[-1]))))
        sensitivity[phase]=metrics
    return dict(source_sha256=HAFNER,variants=table,metrics=sensitivity)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('figure',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    save(args.output,audit(args.figure))
