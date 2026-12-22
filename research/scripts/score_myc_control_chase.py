"""Recover basal human MYC RNA and protein disappearance from independent published figures."""
import argparse
import gzip
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np

from score_flat90_transfer import RESULTS,read_json,require,save,sha

SEAL=RESULTS/'myc_control_chase_forecast.json.gz'
SEAL_SHA='d4d21a6d4567c0f4d26fada93e0fa8467be260457ed346c2948c12ce79867d68'
MINUTES=[15,30,60,120,240]
# Pixel calibration follows the native images, panel N (RNA) and R (protein).
SOURCES={
    'pdf':('ca3270e85e2a7efe4b6266e9be3712006d14e6f002611a9a93227e38a3798933',
           {'RNA':(64,223,821,714,[753,772,792,812,819]),'protein':(84,272,1206,1105,[1130,1194,1189,1205,1206])}),
    'pmc':('834d73321cc39ea9ef690c7fbfb8b9cafdbb763ca264314ed7f523c0ab32d33e',
           {'RNA':(56,198,728,633,[660,684,702,720,726]),'protein':(74,242,1070,980,[1003,1059,1055,1069,1069])})}


def blue_point(rgb,x,y,radius):
    block=rgb[y-radius:y+radius+1,x-2:x+3].astype(float)
    contrast=block[:,:,2]-np.maximum(block[:,:,0],block[:,:,1])
    intensity=np.where(contrast>45,contrast,0)
    require(intensity.sum()>0,'Unresolved blue control marker')
    return float(np.average(np.arange(y-radius,y+radius+1),weights=intensity.sum(axis=1)))


def read_points(directory):
    outputs={}
    for source,(digest,calibrations) in SOURCES.items():
        path=directory/f'vhcell-chase-{source}.ppm.gz'
        require(sha(path)==digest,'Original figure rendering changed')
        with gzip.open(path,'rb') as f:
            require(f.readline().strip()==b'P6','Unexpected image magic')
            width,height=map(int,f.readline().split())
            require(f.readline().strip()==b'255','Unexpected pixel depth')
            rgb=np.frombuffer(f.read(),dtype=np.uint8).reshape(height,width,3)
        outputs[source]={}
        for endpoint,(x0,x250,y0,y100,locators) in calibrations.items():
            curves={}
            for radius in (2,3,4):
                centers=[blue_point(rgb,round(x0+(x250-x0)*t/250),y,radius) for t,y in zip(MINUTES,locators)]
                curves[str(radius)]=[max(0.,(y0-y)/(y0-y100)) for y in centers]
            outputs[source][endpoint]=dict(clock_minutes=MINUTES,curves=curves,pixel_fraction=1/(y0-y100))
    return outputs


def study(directory):
    require(sha(SEAL)==SEAL_SHA,'Basal decay forecast changed')
    frozen=read_json(SEAL);points=read_points(directory)
    # Panel P reports densitometry above each uninduced lane. Panel R independently shows the summary plot.
    readings={'RNA_pdf':points['pdf']['RNA']['curves']['3'],'protein_bands':[.8,.1,.3,0.,0.],
              'protein_plot':points['pdf']['protein']['curves']['3']}
    prior=frozen['fraction'];scores={}
    for method,observed in readings.items():
        endpoint=method.split('_')[0]
        scores[method]={name:mean(abs(v-f(t)) for t,v in zip(MINUTES,observed)) for name,f in
                        [('constant',lambda t:1.),*[(g,lambda t,r=r:r[t]) for g,r in prior.items() if g.startswith(endpoint)]]}
    reported={'RNA':32.2,'protein':14.3}
    return dict(source_publication='10.1158/1541-7786.MCR-22-0122',forecast_sha256=SEAL_SHA,
                native_pixel_curves=points,printed_fractions_and_primary_plot=readings,
                half_minutes=reported,models_half_minutes=frozen['half_minutes'],mae_fraction=scores,
                half_time_absolute_log2_error={k:abs(log2(v/reported[k.split('_')[0]])) for k,v in frozen['half_minutes'].items()},
                source_sha256={p.name:sha(p) for p in directory.glob('*.jpg')},scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('directory',type=Path)
    save(RESULTS/'myc_control_chase_external_score.json',study(cli.parse_args().directory))
