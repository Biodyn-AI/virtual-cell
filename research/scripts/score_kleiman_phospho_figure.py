"""Read colored MCF10A gefitinib markers from the Kleiman publisher figures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate


ROOT=Path(__file__).resolve().parents[1]
FIGURES={3:'74c671f5243ca47633843edecb39667ad9b1cf16e5308c68db6cc784dd4402b0',
         4:'9375f199787fae6f3c5e3946b1245b44e97f2ce3999c99cfd936bc0f65136668'}
# The x candidates come from the x projection of eroded red markers. Axis ticks
# are independent of those red marks. All published ordinate labels are linear.
PANELS={
    'EGFR_pY1173':(3,'triangle',[284,293,317,358,494,807],[180,285,393,497,600,709,811],
                   [0,10,20,30,40,50,60],[2610.5,2518.5,2426.5,2331.5,2236.5,2144.5],(2120,2630)),
    'Akt_pS473':(4,'square',[599,628,703,820,1204],[302.5,450,598.5,746,894.5,1042,1190.5],
                 [0,5,10,15,20,25,30],[713,603.5,493.5,382.5,273,162],(80,735)),
    'ERK_pT202_Y204':(4,'square',[617,647,725,848,1249],[308,462.5,617.5,772,925,1079.5,1234.5],
                      [0,5,10,15,20,25,30],[1825,1717.5,1610.5,1503,1395.5,1288.5],(1210,1850))}


def marker_template(shape,radius):
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    if shape=='square':
        return np.ones(x.shape,dtype=bool)
    if shape=='triangle':
        return abs(x)<=(y+radius)/2
    if shape=='diamond':
        return abs(x)+abs(y)<=radius
    raise ValueError('Unknown chart marker')


def locate_marker(mask,expected_x,shape,radius):
    # Reward filling the expected symbol, discount a blank surrounding border,
    # and search the indicated x neighborhood without assuming a response level.
    r=radius
    center=int(round(expected_x))
    if not r+7<=center<mask.shape[1]-r-7:
        raise ValueError('Marker search would leave the figure')
    local=mask[:,center-r-7:center+r+8].astype(float)
    symbol=marker_template(shape,r)
    outer=np.ones((2*r+7,2*r+7),bool)
    outer[3:-3,3:-3]=~symbol
    fill=correlate(local,symbol.astype(float),mode='constant')/symbol.sum()
    border=correlate(local,outer.astype(float),mode='constant')/outer.sum()
    fit=fill-.3*border
    candidates=fit[:,r+4:r+11]
    y,x=np.unravel_index(candidates.argmax(),candidates.shape)
    x+=r+4
    if fill[y,x]<.8:
        raise ValueError('Expected a filled marker at x='+str(expected_x))
    return int(x+center-r-7),int(y),float(fill[y,x])


def measure(folder):
    from PIL import Image
    report=dict(study='Kleiman et al. 2011',minutes_after_EGF_until_drug=10,
        EGF_ng_ml=100,gefitinib_uM=10,source_sha256=FIGURES,
        ordinate='printed relative phospho-signal with empirical scaling; absolute fold in molecules unavailable',assays={})
    pixels={}
    for f,digest in FIGURES.items():
        path=folder/f'figure{f}.jpg'
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed graph source '+path.name)
        pixels[f]=np.array(Image.open(path).convert('RGB'),dtype=np.int16)
    for name,(f,shape,centers,xticks,minutes,yticks,(top,bottom)) in PANELS.items():
        red,green,blue=pixels[f][top:bottom].transpose(2,0,1)
        x_axis=np.polyfit(xticks,minutes,1)
        y_axis=np.polyfit(yticks,np.arange(6)*.2,1)
        variations={}
        for radius,cutoff in [(9,48),(8,36),(10,66)]:
            mask=(red-green>cutoff)&(red-blue>cutoff)
            marks=[locate_marker(mask,x,shape,radius) for x in centers]
            yy=np.array([a[1]+top for a in marks])
            xx=np.array([a[0] for a in marks])
            # All intervals begin at the first drug marker. The paper prints
            # the x origin at 10 min, with slight lateral offsets for some series.
            post=np.polyval(x_axis,xx)-np.polyval(x_axis,xx[0])
            variations[f'{radius}px_{cutoff}']=dict(x_pixels=xx.tolist(),y_pixels=yy.tolist(),
                member_fraction=[a[2] for a in marks],minutes_after_drug=post.tolist(),
                ordinate=np.polyval(y_axis,yy).tolist())
        primary=variations['9px_48']
        if min(np.diff(primary['minutes_after_drug']))<=0:
            raise ValueError('Painted marker order differs from the assay')
        yvar=np.array([v['ordinate'] for v in variations.values()])
        xvar=np.array([v['minutes_after_drug'] for v in variations.values()])
        report['assays'][name]=dict(primary=primary,threshold_size_sensitivity=variations,
            ordinate_readback_envelope=np.column_stack((yvar.min(axis=0)-2*abs(y_axis[0]),yvar.max(axis=0)+2*abs(y_axis[0]))).tolist(),
            clock_readback_envelope=np.column_stack((xvar.min(axis=0)-2*x_axis[0],xvar.max(axis=0)+2*x_axis[0])).tolist(),
            x_ticks_pixels=xticks,x_ticks_minutes=minutes,y_ticks_pixels=yticks,
            max_y_tick_error=float(abs(np.polyval(y_axis,yticks)-np.arange(6)*.2).max()))
    return report


def untreated(folder):
    from PIL import Image
    measured=ROOT/'results/kleiman_gefitinib_signals.json'
    original=json.loads(measured.read_bytes())
    if sha256(measured.read_bytes()).hexdigest()!='d5ed1fe716cdf9fc6c0e4498ff6f2b3319852c55ccebf4904ce71fe05ad1d382':
        raise ValueError('Use the originally released inhibitor markers')
    # Red and blue traces coincide at intervention time. The visible red
    # symbol supplies that shared point because it overpaints the blue symbol.
    series={'EGFR_pY1173':[179,201,None,494,807],'Akt_pS473':[303,422,None,1189],
            'ERK_pT202_Y204':[308,434,None,1234]}
    record=dict(inhibitor_measurements_sha256=sha256(measured.read_bytes()).hexdigest(),assays={})
    for name,centers in series.items():
        f,_,_,xticks,clock,yticks,(top,bottom)=PANELS[name]
        path=folder/f'figure{f}.jpg'
        if sha256(path.read_bytes()).hexdigest()!=FIGURES[f]:
            raise ValueError('Different figure for untreated series')
        rgb=np.array(Image.open(path).convert('RGB'),dtype=np.int16)
        red,green,blue=rgb[top:bottom].transpose(2,0,1)
        origin=original['assays'][name]['primary']
        variations={}
        for radius,cutoff in [(12,38),(10,24),(11,45)]:
            mask=(blue-red>cutoff)&(blue-green>cutoff*.5)
            marks=[locate_marker(mask,x,'diamond',radius)[:2] if x is not None else
                   (origin['x_pixels'][0],origin['y_pixels'][0]-top) for x in centers]
            px,py=np.array(marks).T
            xaxis=np.polyfit(xticks,clock,1)
            yaxis=np.polyfit(yticks,np.arange(6)*.2,1)
            variations[f'{radius}px_{cutoff}']=dict(minutes_from_EGF=np.polyval(xaxis,px).tolist(),
                 ordinate=np.polyval(yaxis,py+top).tolist(),x_pixels=px.tolist(),y_pixels=(py+top).tolist())
        record['assays'][name]=dict(primary=variations['12px_38'],sensitivity=variations,
                   shared_intervention_index=centers.index(None))
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--untreated',action='store_true')
    args=parser.parse_args()
    output=ROOT/'results'/('kleiman_untreated_signals.json' if args.untreated else 'kleiman_gefitinib_signals.json')
    body=json.dumps(untreated(args.folder) if args.untreated else measure(args.folder),sort_keys=True,indent=2,allow_nan=False)+'\n'
    if output.exists() and output.read_text()!=body:
        raise ValueError('A different source readback is already saved')
    output.write_text(body)
