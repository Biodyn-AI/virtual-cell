"""Read the authors' site/total quantifications at each held dose-clock and physical replicate."""
import argparse
from math import log2
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from forecast_hillis_alpelisib_akt import CLOCKS, OUT
from register_hillis_alpelisib_akt import CHART_FILES, PDF_SHA, SEAL, register
from score_flat90_transfer import RESULTS, read_json, require, save, sha

SCORE=RESULTS/'hillis_alpelisib_s473_external_score.json.gz'
PANELS={'S2B':dict(png='quantification-000.png',top=.8,ticks=5,counts=1,
                    clusters={5:(1197,1384),1440:(1228,1415),2880:(1259,1446)}),
        'S3B':dict(png='quantification-001.png',top=.3,ticks=4,counts=2,
                    clusters={1440:(1222,1396),2880:(1265,1440)})}


def points(image, window, contrast):
    x0,x1,y0,y1=window
    cut=image[y0:y1,x0:x1].astype(int)
    ink=(np.ptp(cut,axis=2)>contrast)&(cut.max(axis=2)<250)
    regions,n=label(ink,np.ones((3,3),dtype=int))
    found=[]
    for i,area in enumerate(find_objects(regions),1):
        if area is None: continue
        iy,ix=np.where(regions[area]==i)
        if 20<=len(ix)<=180:
            found.append([x0+area[1].start+float(ix.mean()),y0+area[0].start+float(iy.mean()),len(ix)])
    require(n>=len(found),'Unresolved marker components')
    return sorted(found)


def measurements(zero,top,top_units,vehicle_rows,drug_rows):
    require(zero>top and min(zero-y for y in vehicle_rows+drug_rows)>0, 'Points at or below the zero reference')
    def quantity(rows):return [top_units*(zero-y)/(zero-top) for y in rows]
    v=quantity(vehicle_rows);d=quantity(drug_rows)
    # Point offsets encode overlap of dots, without assigning cross-condition pair identities.
    ratios=[x/y for x in d for y in v]
    return dict(vehicle=v,drug=d,ratio=mean(d)/mean(v),unpaired_envelope=[min(ratios),max(ratios)])


def read_panel(path, panel):
    a=np.asarray(Image.open(path).convert('RGB'))
    require(a.shape==(1270,1926,3),'Unexpected original image layout')
    dark=a.max(axis=2)<100
    axis=int(np.argmax(dark[85:410,1120:1165].sum(0)))+1120
    ticks=[y for y in range(80,418) if dark[y,axis-6:axis-1].all()]
    bands=np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1)
    heights=[float(np.mean(b)) for b in bands]
    require(len(heights)==panel['ticks'] and max(np.diff(heights))-min(np.diff(heights))<1.5,
            'Unexpected linear tick scale')
    top,zero=heights[0],heights[-1];cases={};marked={}
    for contrast in (12,20,32):
        dots=points(a,(1150,1475,80,422),contrast);marked[contrast]=dots
        for time,(vehicle,drug) in panel['clusters'].items():
            v=[q[1] for q in dots if abs(q[0]-vehicle)<13]
            d=[q[1] for q in dots if abs(q[0]-drug)<13]
            require(len(v)==len(d)==panel['counts'], 'Changed panel, replicate count or treatment x-position')
            x=measurements(zero,top,panel['top'],v,d)
            case=cases.setdefault(time,dict(threshold_ratios={}))
            case['threshold_ratios'][contrast]=x['ratio']
            if contrast==20:
                case.update(x)
                # Move each treatment centroid by one pixel in opposite directions, and the common zero by one pixel.
                bounds=[measurements(zero+dz,top,panel['top'],[y-dy for y in v],[y+dy for y in d])['ratio']
                        for dy in (-1.,1.) for dz in (-1.,1.)]
                case['pixel_ratio_bounds']=[min(bounds),max(bounds)]
    return dict(axis_x=axis,ticks_y=heights,marker_components=marked,cases=cases)


def score(directory,expected_seal):
    require(sha(SEAL)==expected_seal and read_json(SEAL)==register() and sha(directory/'hillis_sapp.pdf')==PDF_SHA
            and all(sha(directory/n)==k for n,k in CHART_FILES.items()),'Changed assay source or forecast')
    source={label:read_panel(directory/p['png'],p) for label,p in PANELS.items()}
    model=read_json(OUT);predictions={k:v['ratios']['certain'] for k,v in model['arms'].items()}
    predictions['constant']=[1.]*len(CLOCKS);by_model={}
    for name,pred in predictions.items():
        errors={}
        for panel,obs in source.items():
            errors[panel]={t:dict(observed=row['ratio'],predicted=pred[CLOCKS.index(t)],
                                  ratio_error=abs(row['ratio']-pred[CLOCKS.index(t)]),
                                  log2_error=abs(log2(row['ratio']/pred[CLOCKS.index(t)])))
                           for t,row in obs['cases'].items()}
        summary={m:mean(row[m] for p in errors.values() for row in p.values()) for m in ('ratio_error','log2_error')}
        by_model[name]=dict(per_panel_and_time=errors,mean_over_five=summary)
    return dict(seal_sha256=expected_seal,source_sha256=dict(pdf=PDF_SHA,**CHART_FILES),source=source,errors=by_model)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('directory',type=Path);cli.add_argument('--expected-seal',required=True)
    args=cli.parse_args();save(SCORE,score(args.directory,args.expected_seal))
