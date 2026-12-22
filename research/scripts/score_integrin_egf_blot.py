"""Audit untreated-versus-EGF bands in published and uncropped Integrin Figure 5C."""
import argparse
from itertools import product
from math import log2
from pathlib import Path

import numpy as np
from PIL import Image

from forecast_egf_plc_ip3 import FRACTIONS, SEAL, forecast_path
from score_flat90_transfer import RESULTS, read_json, require, save, sha

PARENT_SEAL = '2457e09a6a8bcf1fc5a9474ca76bb7dc502cf0d5aaa562aba1703ec2c41d2854'
ERK_SEAL = '5f049e223345c472debb7675e81e25c9a2f1e4b72e6a87c8f050cf30be9c4fb0'
CROPPED = '043393300175c44661d16e1c4daf062acd65d511e41aee3777245ccd00279dfb'
SUPPLEMENT = 'ecac0410ebcf932aa45c477de127c7fabaca73d9e314bb5e08d7f2de6c7db478'
# Coordinates are given in source Figure 5's 793px width or the supplement's 849px overview.
# Each row has two lane centers, one interval for the target band and two adjacent background strips.
CROP = {'ppERK': ((680,701),(139,156),(130,137),(157,165)),
        'pAKT': ((678,699),(222,241),(217,221),(244,251)),
        'pPLC': ((678,699),(268,288),(259,266),(289,294)),
        'tubulin': ((680,700),(187,201),(176,184),(202,208)),
        'GAPDH': ((678,699),(313,325),(301,310),(326,335))}
FULL = {'ppERK': ((681.3,695.1),(228.2,238),(224.5,227.5),(239.5,246.5)),
        'pAKT': ((675.8,689.3),(346.2,354.7),(340,345.5),(355.4,358.8)),
        'pPLC': ((675.7,689.1),(414.8,427.2),(406,412.5),(428.2,431.7)),
        'tubulin': ((681.8,695.6),(280.1,287.0),(271,278),(288.5,296)),
        'GAPDH': ((675.6,689.1),(470.4,476.8),(460.5,469),(477.5,484))}


def lane_signal(image,x0,x1,y0,y1,above,below):
    bands = image[y0:y1,x0:x1]
    top,bottom = image[above[0]:above[1],x0:x1],image[below[0]:below[1],x0:x1]
    require(min(bands.size,top.size,bottom.size)>0,'Empty image region')
    background = np.vstack((top,bottom))
    # Subtract local column-wise background to accommodate vertical blot streaks.
    offsets = np.median(background,axis=0)
    net = float(np.mean(offsets-bands))
    rows = np.mean(background-offsets,axis=1)
    noise = max(1.,float(3*1.4826*np.median(abs(rows-np.median(rows)))),
                abs(float(np.median(top)-np.median(bottom)))/2)
    return dict(net=net,noise=noise,lower=max(0.,net-noise),upper=max(0.,net)+noise,
                detected=net>noise,dark_pixel_fraction=float(np.mean(bands<=2)),box=[x0,x1,y0,y1],
                above=above,below=below)


def normalized_fold(control,treated,ctrl_load,trt_load):
    if not all(r['detected'] for r in (control,treated,ctrl_load,trt_load)):
        return None
    return treated['net']/control['net']*ctrl_load['net']/trt_load['net']


def extract(image,geometry,scale):
    runs = []
    for width,dy in product((3.,4.,5.),(-.65,0.,.65)):
        records = {}
        for name,(centers,band,top,bottom) in geometry.items():
            def pixel(x):
                return round(scale*x)
            records[name] = [lane_signal(image,pixel(x-width),pixel(x+width),pixel(band[0]+dy),pixel(band[1]+dy),
                 tuple(pixel(y) for y in top),tuple(pixel(y) for y in bottom)) for x in centers]
        signals = {}
        for target in ('ppERK','pAKT','pPLC'):
            c,t = records[target]
            signals[target] = {}
            for loading in ('tubulin','GAPDH'):
                a,b = records[loading]
                minimum = t['lower']/c['upper']*a['lower']/b['upper'] if c['upper']>0 and b['upper']>0 else None
                signals[target][loading] = dict(fold=normalized_fold(c,t,a,b),lower_display_estimate=minimum)
        runs.append(dict(half_width=width,shift_y=dy,lanes=records,targets=signals))
    return runs


def score(cropped,uncropped,supplement,parent_forecast):
    require(sha(SEAL)==PARENT_SEAL and sha(parent_forecast)==ERK_SEAL and sha(supplement)==SUPPLEMENT and sha(cropped)==CROPPED,
            'Unverified independent forecast or source')
    images = {}
    for tag,path,geometry,w in [('cropped',cropped,CROP,793),('uncropped',uncropped,FULL,849)]:
        with Image.open(path) as source:
            require(source.size==((793,878) if tag=='cropped' else (2481,3508)),'Source raster dimensions changed')
            raster = np.asarray(source.convert('L'),dtype=np.float32)
        images[tag] = extract(raster,geometry,raster.shape[1]/w)
    forecasts = {}
    for label in FRACTIONS:
        run = read_json(forecast_path(label))['cohorts']['20']['by_EGF_ng_ml']
        forecasts[label] = {d:{m:run[d][m][-1]/run['0'][m][-1] for m in ('ppERK','S473_known','S473_upper')}
                            for d in ('10','20','50','100')}
    clock_path = parent_forecast.with_name('mapk_acute_clock_tight.json.gz')
    require(sha(clock_path)==read_json(parent_forecast)['forecasts'][clock_path.name], 'Different parent ERK curves')
    clock = read_json(clock_path)['profiles']['candidate']['five_minute']
    forecasts['accelerated_ERK'] = {d:{'ppERK':clock[str(float(d)*.156)]['ppERK'][-1]/clock['0.0']['ppERK'][-1]}
                                    for d in ('10','20','50','100')}
    summary = {}
    for target in ('ppERK','pAKT','pPLC'):
        summary[target] = {}
        for tag,runs in images.items():
            rows = [v for run in runs for v in run['targets'][target].values()]
            estimates = [v['fold'] for v in rows if v['fold'] is not None]
            lower = [v['lower_display_estimate'] for v in rows if v['lower_display_estimate'] is not None]
            summary[target][tag] = dict(detected_contrasts=len(estimates),total=len(rows),
               fold_range=[min(estimates),max(estimates)] if estimates else None,
               lower_display_range=[min(lower),max(lower)],central=runs[4]['targets'][target])
    central = {}
    for label, doses in forecasts.items():
        central[label] = {}
        for observer, forecast in doses['50'].items():
            target = 'ppERK' if observer=='ppERK' else 'pAKT'
            minimum = min(row['lower_display_range'][0] for row in summary[target].values())
            central[label][observer] = dict(forecast_fold=forecast, minimum_display_ratio=minimum,
                deficit_below_display_range_log2=max(0.,log2(minimum/forecast)) if minimum>0 else None)
    return dict(central=central,forecast_seals=[PARENT_SEAL,ERK_SEAL],image_sources=[CROPPED,SUPPLEMENT],
                rendered_uncropped_sha256=sha(uncropped),raw_layers=images,summary=summary,model_folds=forecasts,
                score_code_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cropped','uncropped','supplement','parent_forecast'):
        parser.add_argument(arg,type=Path)
    opts = parser.parse_args()
    path = RESULTS/'integrin_egf_five_minute_blot.json.gz'
    save(path,score(opts.cropped,opts.uncropped,opts.supplement,opts.parent_forecast))
    print(sha(path))
