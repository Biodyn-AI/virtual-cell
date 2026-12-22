"""949. Detect a persistent departure from the cell's earlier movement and shape."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit,ndtr
from scripts import systems_division_pilot as parent
from scripts import systems_division_renewal as b
from scripts import repeat_live_observation as observe
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-transitions'
PLAN = '1fc1679f6257ffc9a9ebba8ba92b19d85b4630d4c543e8c80277db514876d2df'
PRIOR = '78f8da87f392f94de42386de776792d8762a3c7fa48f9d7ba70c875522664e23'
HISTORY = b.BASE/'2026-12-17-division-trajectory-inputs'
SEQUENCE = '0e6eb6b822eba9ea14fdd9ba3bf647f2846b5fa29b7dd767c87a69d4a277ba15'
MODES = ('pooled','short','latest','no_flip','raw','state')
NAMES = tuple('jump_'+k for k in (*MODES[:-1],'rotate','no_loss','direct','local','order','levels','state'))
require = b.require


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_transitions_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


def steps(seq,mask):
    require(seq.shape==(len(mask),17,4) and mask.shape==seq.shape[:2] and mask.dtype==bool
            and mask[:,:5].all() and not (mask[:,1:] & ~mask[:,:-1]).any()
            and np.isfinite(seq).all(),'Invalid visible history')
    delta = np.subtract(seq[:,:-1],seq[:,1:],dtype=float)
    delta[:,:,2] = np.log1p(4*np.hypot(delta[:,:,2],delta[:,:,3]))
    return delta[:,:,:3].copy()


def ratio(dot,norm):
    t = dot/np.sqrt(1.+norm)
    return 2.*ndtr(t)*np.exp(.5*t*t)/np.sqrt(1.+norm)


def states(delta,valid,source,mode):
    """Marginalize the switch time. The older steps exclude the hypothesized switch."""
    if mode=='raw':
        return delta[:,:3].reshape(len(delta),9)
    require(mode in MODES,'Unknown transition')
    directions = np.array([[-1,0,0],[0,-1,0],[0,0,1],[-1,-1,1],[1,1,1]],float)
    norm = (directions**2).sum(1)
    duration = 1 if mode=='latest' else 3
    end = {'pooled':0,'short':4}.get(mode,16)
    evidence = np.zeros((len(delta),6))
    for k in range(1,duration+1):
        history = delta[:,k:end]*valid[:,k:end,None]
        mass = valid[:,k:end].sum(1)[:,None]+4
        mean = (4*source[0]+history.sum(1))/mass
        variance = (4*source[1]+(history**2).sum(1))/mass-mean**2
        scaled = (delta[:,:k]-mean[:,None])/np.sqrt(np.maximum(variance[:,None],1.e-8))
        z = np.clip(scaled,-4,4)
        evidence[:,:5] += ratio(z.sum(1)@directions.T,k*norm)/duration
        if k==2 and mode!='no_flip':
            flip = (z[:,0,:2]-z[:,1,:2]).sum(1)
            speed = z[:,:,2].sum(1)
            evidence[:,5] = .5*(ratio(speed+flip,6)+ratio(speed-flip,6))
    return evidence/(6+evidence.sum(1,keepdims=True))


def odds(p):
    return logit(np.clip(p,1.e-5,.99999))


def corrections(raw,lag,f,extra):
    """Fit conditional split odds on resolved records, interruption odds on all."""
    n = len(lag)
    terms = odds(raw)
    if extra is not None:
        risk = raw[:,0]*(1.-raw[:,1])
        terms = np.column_stack((terms,extra,extra*(risk/(.1+risk))[:,None]))
    estimates,record = [],[]
    for j,(mask,event) in enumerate([(lag>=0,lag>0),(np.ones(n,bool),lag<0)]):
        take = np.r_[np.flatnonzero(mask),np.arange(n,len(terms))]
        values,fit = b.calibrate(terms[take],terms[take,j],f[:n][mask],event[mask])
        estimates.append(values)
        record.append(fit)
    return np.column_stack(estimates),record


def observed(values):
    return values[:,0]*(1.-values[:,1])


def forecast(delta,valid,source,raw,lag,f,h,base):
    n = len(lag)
    require(np.array_equal(np.unique(h[:n]),np.arange(24,48,2)) and
            np.array_equal(np.unique(h[n:]),np.arange(48,72,2)),'Misaligned forward pilot')
    naive,zero = corrections(raw,lag,f,None)
    note = {'zero':zero}
    forecasts = {}
    def adjust(s):
        return expit(odds(base)+odds(observed(s))-odds(observed(naive)))
    for mode in MODES:
        extra = np.vstack([states(delta[i:i+16384],valid[i:i+16384],source,mode)
                           for i in range(0,len(delta),16384)])
        scores,note[mode] = corrections(raw,lag,f,extra)
        forecasts[mode] = adjust(scores)
    # The full mode is last. Rotate only the query features, never the pilot.
    rotated = extra.copy()
    for ix in observe.images(f[n:],h[n:]):
        rotated[n+ix] = extra[n+np.roll(ix,1)]
    exchange,retrained = corrections(raw,lag,f,rotated)
    require(retrained==note['state'],'Rotation changed pilot fit')
    forecasts['rotate'] = adjust(exchange)
    forecasts['no_loss'] = adjust(np.column_stack([scores[:,0],naive[:,1]]))
    forecasts['local'] = observed(scores)
    forecasts['direct'] = expit(odds(base)+odds(observed(scores))-odds(observed(raw[n:])))
    forecasts['order'],forecasts['levels'] = np.empty_like(base),np.empty_like(base)
    for ix in observe.images(f[n:],h[n:]):
        old,new = base[ix],forecasts['state'][ix]
        forecasts['order'][ix] = parent.parent.assign(new,np.sort(old)[::-1])
        forecasts['levels'][ix] = parent.parent.assign(old,np.sort(new)[::-1])
    matrix = np.column_stack([forecasts[k[5:]] for k in NAMES])
    require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Invalid probabilities')
    return matrix,extra,note


def read(site):
    x,f,lag,_,key = b.inputs(site)
    h = x[:,0]
    parent.boundary(h,lag)
    item = 'history_'+site+'.npz'
    digest = b.manifest(HISTORY/'SHA256SUMS',SEQUENCE)[item]
    path = '2026-12-14-division-live-history/'+site+'/pilot.npz'
    pin = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs'][path]
    with np.load(b.checked(b.BASE/path,pin)) as pilot:
        ix = np.flatnonzero(pilot['x'][:,0]%2==0)
        keys = np.r_[pilot['key'][ix],key]
        train = len(pilot['key'])
    with np.load(b.checked(HISTORY/item,digest),allow_pickle=False) as history:
        rows = np.r_[ix,np.arange(train,train+len(key))]
        require(int(history['train_n'])==train and len(history['hour'])==train+len(key),'Wrong history')
        for k,r in [('hour',h),('key',keys),('field',f)]:
            np.testing.assert_equal(history[k][rows],r)
        seq,mask = history['seq'][rows],history['mask'][rows]
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    delta = steps(seq,mask)
    pre,keep = h<24,h>=24
    require(h[pre].max()==22 and len(delta)==len(h),'Pretraining clock')
    sample = delta[pre,0]
    source = np.stack((sample.mean(0),(sample**2).mean(0)))
    prior = b.load(previous(site+'.npz'))
    forward = b.load(parent.previous(site+'.npz'))
    for packet in [prior,forward]:
        for k,r in [('hour',h[len(lag):]),('key',key),('field',f[len(lag):])]:
            np.testing.assert_equal(packet[k],r)
    np.testing.assert_equal(prior['names'],parent.NAMES)
    np.testing.assert_equal(forward['names'],parent.parent.NAMES)
    raw = forward['raw']
    require(raw.shape==(int(keep.sum()),2) and np.isfinite(raw).all(),'Conditional probability shape')
    return delta[keep],mask[keep,1:],source,raw,lag[keep[:len(lag)]],f[keep],h[keep],prior


def issue(pin):
    freeze(pin)
    files = {}
    for site in b.SITES:
        delta,valid,source,raw,lag,f,h,prior = read(site)
        base = prior['pred'][:,-1]
        scores,weights,meta = forecast(delta,valid,source,raw,lag,f,h,base)
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=scores,names=NAMES,base=base,weights=weights,source=source,
                     **{k:prior[k] for k in ('key','hour','field','birth')})
        entry = dict(file=b.digest(path),pilot=len(lag),events=int((lag>0).sum()),
                     interruptions=int((lag<0).sum()),queries=len(base))
        print(site,entry,flush=True)
        files[site] = dict(**entry,models=meta)
        del delta,valid,source,raw,lag,f,h,prior,scores,weights
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/f'{site}.npz',entry['file'])
        require(entry['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=949,sites=files,names=NAMES,prior=PRIOR,sequence=SEQUENCE,lock=pin)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
