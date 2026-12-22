"""Forecast G1 and mitosis at 3 h from raw causal size windows in the original eLife plate."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.optimize import lsq_linear

from competitive_cycle_mass import TRAIN_SHA
from competitive_cycle_score import forecasts, score_endpoint
from hms48_source import digest
from lineage_clock import load, save


ARCHIVE = 'elife-26947-fig3-data2-v1.zip'
ZIP_SHA = 'c229ca8eb889489af330e6483b1e86797d1274989abdc60c9c58666735faac91'
WELLS = ('DMSO_C7','DMSO_D7','p38i_E7','mTORi_F7')


def prefix(frames, area):
    frames, area = np.asarray(frames).ravel()[:13], np.asarray(area).ravel()[:13]
    # Frames begin at birth. Reject missing timepoints instead of shifting windows to later data.
    if len(frames) != 13 or not np.array_equal(frames, np.arange(13)):
        return None
    if not np.all(np.isfinite(area[3:13])) or np.any(area[3:13] <= 0):
        return None
    early, late = np.median(area[3:7]), np.median(area[9:13])
    return float(np.log(early)), float(np.log(late/early))


def table(obj):
    props = obj.properties
    return {str(name.item()):value for name,value in zip(props['varnames'].ravel(),props['data'].ravel())}


def wells(raw):
    from matio import load_from_mat
    if digest(raw/ARCHIVE) != ZIP_SHA:
        raise ValueError('Original eLife source has changed')
    with TemporaryDirectory() as directory, ZipFile(raw/ARCHIVE) as archive:
        mat = archive.extract('Time-lapse experiment/newtrack.mat',directory)
        root = table(load_from_mat(mat,raw_data=True)['newtrack'])
    if root['Ri'].ravel().tolist() != [3,4,5,6] or root['Ci'].ravel().tolist() != [7]*4:
        raise ValueError('Unexpected well map')
    return {name:table(source) for name,source in zip(WELLS, root['FullTracks'].ravel())}


def inputs(records):
    ids, inputs = [], []
    for i,(track,birth) in enumerate(zip(records['Feat'].ravel(),records['Start'].ravel())):
        frame = table(track)
        # Check the documented birth frame rather than silently resetting a truncated trajectory.
        pair = prefix(frame['Ti'].ravel()[:13]-birth,frame['Area'])
        if pair is not None:
            ids.append(i)
            inputs.append(pair)
    return np.array(ids),np.array(inputs)


def duration(records, indices):
    # The authors' MATLAB analysis divides both deposited frame durations by four.
    return np.c_[records['EG1Tt'].ravel()[indices], records['mTt'].ravel()[indices]]/4.


def direct_predictors(train, receiving, y):
    def designs(x):
        u,v = x.T
        ones = np.ones_like(u)
        return {'log_size':np.c_[ones,u], 'growth':np.c_[ones,v], 'log_size_growth':np.c_[ones,u,v],
                'quadratic':np.c_[ones,u,v,u*v,u*u,v*v]}
    fit, target = designs(train), designs(receiving)
    curves = {label:target[label] @ np.linalg.lstsq(x,y,rcond=None)[0] for label,x in fit.items()}
    scales = np.maximum(np.std(train,axis=0),1e-8)
    k = max(3,int(np.ceil(.2*len(train))))
    curves['neighbors'] = np.array([np.median(y[np.argsort(np.linalg.norm((train-point)/scales,axis=1))[:k]])
                                     for point in receiving])
    curves['median'] = np.full(len(receiving),np.median(y))
    return curves


def predict(x,y,receiving,reference):
    # A C7 control is available in exactly the same measurement units as the held wells.
    # All size ranks use only C7's training distribution. Values outside support clamp to a donor boundary.
    ordered=np.sort(x[:,0])
    plotting=(np.arange(len(x))+.5)/len(x)
    train_ranks=np.interp(x[:,0],ordered,plotting)
    query_ranks=np.interp(receiving[:,0],ordered,plotting)
    training=forecasts(reference,train_ranks)
    source=forecasts(reference,query_ranks)
    out={}
    for idx,endpoint in enumerate(('g1','mitosis')):
        end=30. if endpoint=='g1' else np.inf
        target=np.minimum(y[:,idx],end)
        held = {m:np.asarray(v) for m,v in source[endpoint].items()}
        local = direct_predictors(x,receiving,target)
        held.update({'local_'+m:v for m,v in local.items()})
        for model in ('heldt','native'):
            clock=model+'_dilution'
            prior=training[endpoint][clock]
            held[model+'_offset']=source[endpoint][clock]+np.median(target-prior)
            fit=np.c_[np.ones(len(x)),prior,x[:,1]]
            coef=lsq_linear(fit,target,bounds=([-np.inf,0.,-np.inf],[np.inf,np.inf,np.inf])).x
            held[model+'_growth']=np.c_[np.ones(len(receiving)),source[endpoint][clock],receiving[:,1]] @ coef
        if endpoint=='g1':
            held['six_hours']=np.full(len(receiving),6.)
        else:
            post=float(np.median(y[:,1]-y[:,0]))
            for method in ('local_log_size_growth','local_quadratic','native_growth','heldt_growth'):
                held[method+'_plus_postg1']=np.asarray(out['g1'][method])+post
        out[endpoint]={m:np.clip(v,3.,end).tolist() for m,v in held.items()}
    return out


def freeze(raw,source):
    plate=wells(raw)
    src=plate[WELLS[0]]
    ids,x=inputs(src)
    y=duration(src,ids)
    ok=np.isfinite(y).all(axis=1)&(y[:,0]>3.)&(y[:,1]>y[:,0])
    if ok.sum()<100:
        raise ValueError(f'Only {ok.sum()} eligible donor tracks')
    panels={}
    for well in WELLS[1:]:
        ids,features=inputs(plate[well])
        panels[well]={'ids':ids.tolist(),'forecasts':predict(x[ok],y[ok],features,source['lines']['RPE'])}
    return {'source_sha256':TRAIN_SHA, 'raw_sha256':ZIP_SHA, 'donor_n':int(ok.sum()),'panels':panels}


def score(raw,locked):
    plate=wells(raw)
    out={}
    for well,panel in locked['panels'].items():
        y=duration(plate[well],panel['ids'])
        valid=np.isfinite(y).all(axis=1)&(y[:,0]>3.)&(y[:,1]>y[:,0])
        scores={}
        for i,end in enumerate(('g1','mitosis')):
            obs=y[valid,i]
            if end=='g1':
                obs=np.minimum(obs,30.)
            predictions={m:np.array(v)[valid] for m,v in panel['forecasts'][end].items()}
            scores[end]=score_endpoint(obs,predictions)
        out[well]={'excluded':int((~valid).sum()),'endpoints':scores}
    return {'panels':out}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','score'))
    for key in ('raw','input','output'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    locked = TRAIN_SHA if a.stage=='freeze' else 'e8e7b14efe0fa824200db13c2edc65b70c74e22af955deb8a8a1ce046caf3f4b'
    if digest(a.input)!=locked:
        parser.error('Expected registered forecasts or source clock')
    payload=(freeze if a.stage=='freeze' else score)(a.raw,load(a.input))
    payload['upstream_sha256']=digest(a.input)
    save(a.output,payload)
