"""Read paired colored FPDc markers from the four published Pan dose-response figures."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label

from human_coupling_v3 import TRAIN, digest
from human_coupling_v3_pan_score import compare

# Axis limits, plot boundaries and panel labels transcribed from the deposited figure PDF.
# Coordinates are original embedded pixels, with no PDF page margins or display rescaling.
PANELS=(
 ([(77,330),(523,779)],[(84,476),(593,988),(1105,1499),(1621,2015)],
  [('azimilide',0,2),('bepridil',0,2),('disopyramide',0,2),('dofetilide',1,1.5),('ibutilide',0,3),('quinidine',0,1.5),('sotalol',0,2.5),('vandetanib',0,1.5)]),
 ([(112,445),(674,1007),(1235,1568),(1797,2130)],[(68,608),(800,1316),(1504,2020)],
  [('astemizole',0,4),('chlorpromazine',0,2),('cisapride',0,1.5),('clarithromycin',0,2),('clozapine',0,2.5),('domperidone',0,2),('droperidol',0,2),('ondansetron',.8,1.8),('pimozide',0,2),('risperidone',0,2.5),('terfenadine',0,1.5)]),
 ([(100,434),(675,1010),(1222,1557)],[(101,622),(806,1338),(1501,2020)],
  [('diltiazem',0,1.5),('loratadine',0,2),('ranolazine',0,1.5),('metoprolol',.6,1.6),('mexiletine',1.05,1.25),('nifedipine',.8,1.2),('nitrendipine',0,1.5),('tamoxifen',0,2),('verapamil',0,1.5)]),
 ([(82,340),(551,809)],[(79,480),(597,1013),(1119,1519),(1622,2019)],
  [('amiodarone',0,1.5),('flecainide',0,2),('moxifloxacin',0,3),('e4031',0,3),('methadone',0,2),('nicotinamide',0,3),('mannitol',0,4)]))


def axis_edge(dark,guess,left,right):
    start=int(guess)-7;counts=dark[start:start+15,left+20:right-16].sum(1)
    selected=np.flatnonzero(counts>=.92*counts.max());return float(start+np.median(selected))


def read_panel(image,bounds,limits):
    left,right,yt,yb=bounds;low,high=limits
    r,g,b=image.transpose(2,0,1);blue=(b>140)&(r<80)&(g<80);pink=(r>125)&(b>125)&(g<85);dark=image.max(2)<100
    top=axis_edge(dark,yt,left,right);bottom=axis_edge(dark,yb,left,right)
    y0,y1=int(top)-10,int(bottom)+12;x0,x1=left+14,right-8
    col=(blue|pink)[y0:y1,x0:x1].sum(0)>1
    groups,n=label(col); found=[]
    for i in range(1,n+1):
        x=np.flatnonzero(groups==i)+x0
        if len(x)<4:continue
        record=dict(xcenter=float(np.mean(x)),top_pixel=top,bottom_pixel=bottom)
        for name,mask in [('pre',blue),('post',pink)]:
            yy,xx=np.where(mask[y0:y1,x.min():x.max()+1]);yy+=y0
            if len(yy)<3:
                record[name]=None;record[name+'_y']=None;continue
            # The vertical midpoint of visible colored pixels estimates the marker center.
            center=.5*(float(yy.max())+float(yy.min()));record[name+'_y']=center
            record[name]=float(low+(bottom-center)*(high-low)/(bottom-top))
        found.append(record)
    return found


def assay(source,a):
    graphics=a/'pan_figures';graphics.mkdir(exist_ok=True)
    pdf=source/'Supplementary_Data1.pdf'
    subprocess.run(['pdfimages','-f','2','-l','5','-png',str(pdf),str(graphics/'fig')],check=True)
    design=json.loads((source/'pan_design_um.json').read_text());obs=[]
    for i,(yrect,xrect,panels) in enumerate(PANELS):
        im=np.asarray(Image.open(graphics/f'fig-{i:03}.png').convert('RGB'))
        for j,(drug,low,high) in enumerate(panels):
            if drug not in design or drug=='clarithromycin':continue
            found=read_panel(im,(*xrect[j%len(xrect)],*yrect[j//len(xrect)]),(low,high))
            if len(found)!=len(design[drug]):raise ValueError((drug,len(found),design[drug],found))
            for k,(row,um) in enumerate(zip(found,design[drug]),1):
                pre,post=row['pre'],row['post'];reason=None
                if pre is None or post is None:reason='obscured marker'
                elif pre<=.01*(high-low) or post<=.01*(high-low):reason='indistinguishable from zero duration'
                value=100*(post/pre-1) if reason is None else None
                obs.append(dict(drug=drug,dose=k,um=um,figure='S'+str(i+2),axis_low=low,axis_high=high,**row,change=value,omission=reason))
    return obs


def score_plots(source,a,out):
    nodata=assay(source,a);obs=pd.DataFrame(nodata).set_index(['drug','dose']);f=pd.DataFrame(json.loads((a/'pan_frozen.json').read_text())['forecasts_pct']).set_index(['drug','dose']);
    a1=f.join(obs[['um','change']],how='inner').rename(columns={'change':'observed'});np.testing.assert_allclose(a1.um,a1.micromolar,rtol=0,atol=0);a1=a1.drop(columns=['um','micromolar']);
    held=a1.loc[~a1.index.get_level_values('drug').isin(TRAIN|{'flecainide'})];pri=pd.DataFrame(json.loads((a/'pan_prior_frozen.json').read_text())['forecasts_pct']).set_index(['drug','dose']).drop(columns='micromolar');
    output=dict(source_figure_sha256=digest(source/'Supplementary_Data1.pdf'),source_pixels=nodata,eligible=len(obs),measured=int(obs.change.notna().sum()),
                full_quantitative_curve=compare(held),all=compare(a1),repeat_drug_prior=compare(held.join(pri,how='inner')))
    out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('held',[(k,v['conditions'],v.get('rho')) for k,v in output['full_quantitative_curve'].items() if k in ('native_full','signed_balance','fda_matched_static_3')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','analysis','out'):p.add_argument(k,type=Path)
    a=p.parse_args();score_plots(a.source,a.analysis,a.out)
