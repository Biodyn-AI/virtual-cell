"""Pool precursor shapes across a donor before deriving the 344 fit."""
import json
from pathlib import Path
import numpy as np
from scripts.repeat_citrate_condensation import _check_features, normalized
from scripts.repeat_citrate_smoothing import templates
from scripts.repeat_citrate_closure import forecast

CALIBRATION=json.loads((Path(__file__).resolve().parents[1]/'models/citrate_condensation_v1.json').read_bytes())


def relative_total(x):
    """Use exactly the two relative totals from study 302."""
    _check_features(x)
    mass = 1.-x[:,9,None]
    if np.any(mass<=0):
        raise ValueError('Require positive labeled citrate')
    heavy = (x[:,1:4],x[:,5:9])
    shape = np.column_stack([normalized(v) for v in heavy])
    relative = [v/(v.sum(1,keepdims=True)+mass) for v in heavy]
    return np.column_stack([x,shape,*(v.sum(1) for v in relative)])


CONTROLS=['within_constant','within_mass','within_distance','within_lactate',
          'within_malate','within_no_templates','within_original_templates']

def pool(v,d,mode='adaptive'):
    if (v.ndim!=2 or len(v)==0 or d.shape!=(len(v),) or not np.isfinite(v).all()
        or v.min()<0 or mode not in ('adaptive','constant','mass','distance')):
        raise ValueError('Require aligned nonnegative precursor rows and donor keys')
    answer=v.astype(float,copy=True)
    for donor in np.unique(d):
        select=d==donor
        if select.sum()==1:
            continue
        grouped=v[select]
        mean=grouped.mean(0)
        b=mean.sum()
        if b==0:
            continue
        center=mean/b
        h=grouped.sum(1,keepdims=True)
        shape=np.divide(grouped,h,out=np.zeros_like(grouped,dtype=float),where=h>0)
        prior=.5*(h if mode in ('constant','distance') else b)
        if mode in ('adaptive','distance'):
            distance=.5*np.square(np.sqrt(shape)-np.sqrt(center)).sum(1,keepdims=True)
            prior=prior/(1+16*distance)
        # Reconstruct the original mass. A zero row has no shape to rescue.
        fraction=np.divide(prior,h+prior,out=np.zeros_like(h,dtype=float),where=h>0)
        answer[select]=grouped+fraction*(h*center-grouped)
    return answer

def designs(x,d):
    original=templates(CALIBRATION,x)[:,1:3]
    settings={'closure_double':(relative_total(x),original)}
    for key in [*CONTROLS,'within']:
        adjusted=x.copy()
        mode=key.split('_',1)[-1]
        if mode not in ('mass','distance','constant'):
            mode='adaptive'
        if key!='within_malate':
            adjusted[:,1:4]=pool(x[:,1:4],d,mode)
        if key!='within_lactate':
            adjusted[:,5:9]=pool(x[:,5:9],d,mode)
        profiles=templates(CALIBRATION,adjusted)[:,1:3]
        if key=='within_no_templates':
            profiles=profiles[:,:0]
        if key=='within_original_templates':
            profiles=original
        settings[key]=(relative_total(adjusted),profiles)
    return settings

def predict(terms,y,mass,d,held):
    return forecast(terms[0],y,terms[1],mass,d,held,h=.06)

def classify(x):
    masses=np.column_stack([x[:,1:4].sum(1),x[:,5:9].sum(1)])
    scale=np.median(masses,axis=0)
    if np.any(scale<=0):
        raise ValueError('Require a positive median for each precursor')
    score=(masses/scale).min(1)
    return score<np.median(score)
