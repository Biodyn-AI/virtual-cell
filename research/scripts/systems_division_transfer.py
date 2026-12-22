"""1010. Predict changing recording-level calibration from lagged pilot blocks."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_maturity as parent
from scripts import systems_division_renewal as b
from scripts.systems_division_pilot import previous
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-transfer'
PLAN = 'f5ccd3b76d272807ee8bd8817bceab977dca96006475994eda33f135a0bc0f13'
PRIOR = 'afc1b5e19732ca0eeeb5045bcba993c04d21e9b5ef6b09ebc493e9b3d8dc89d3'
SCORES = '4a8c7d3627592bcbfdb80720b6c69f1f41f1974760fe6c9fedcccf575e90f19a'
MODES = ('persistence','diagonal','first','complete','local','recent','rotate','phase','neural',
         'reverse','joint')
NAMES = tuple('transfer_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_transfer_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    parent.freeze(old['lock'])
    return old


def states(x,y,f,h,units):
    block = (h-24)//6
    assert block.min()>=0 and block.max()<=3
    shape = (len(units),4)
    state = np.zeros((*shape,x.shape[1]))
    valid = np.zeros(shape,bool)
    for i,unit in enumerate(units):
        rows = np.flatnonzero(f==unit)
        for t in range(4):
            take = rows[block[rows]==t]
            if len(take):
                valid[i,t] = True
                g = x[take]
                state[i,t] = np.linalg.solve(g.T@g+.5*np.eye(g.shape[1]),g.T@y[take])
    for t in range(4):
        rows = valid[:,t]
        if rows.any():
            state[rows,t] -= state[rows,t].mean(0)
    return state,valid


def transitions(state,valid,complete=False):
    """Build all recording-deleted ridge systems by subtracting their sufficient statistics."""
    clean = np.where(valid[:,:,None],state,0.)
    I = np.eye(state.shape[2])
    fits = []
    for lag in (1,2,3):
        both = valid[:,:-lag]&valid[:,lag:]
        x = clean[:,:-lag]*both[:,:,None]
        y = clean[:,lag:]
        gram = x.transpose(0,2,1)@x
        cross = x.transpose(0,2,1)@y
        delete = 0 if complete else 1
        fits.append(np.linalg.solve(I+gram.sum(0)-delete*gram,cross.sum(0)-delete*cross))
    return np.stack(fits,axis=1)


def project(state,valid,matrices,mode):
    forecast = np.zeros_like(state)
    for t in range(4,8):
        total = np.zeros(len(state))
        for past in range(3,-1,-1):
            lag = t-past
            weight = valid[:,past]*2.**(-lag/2)
            if mode=='recent':
                weight *= total==0
            matrix = matrices[:,0 if mode=='first' else min(lag,3)-1]
            if mode=='persistence':
                mapped = state[:,past]
            elif mode=='diagonal':
                mapped = state[:,past]*np.diagonal(matrix,axis1=1,axis2=2)
            else:
                mapped = np.einsum('ni,nij->nj',state[:,past],matrix)
            forecast[:,t-4] += weight[:,None]*mapped*2.**(-max(0,lag-3))
            total += weight
        forecast[:,t-4] /= np.where(total>0,total,1.)[:,None]
    return forecast


def prepare(site,prior,receipts):
    name = site+'.npz'
    packet = b.load(b.checked(parent.HOME/name,prior['sites'][site]['file']))
    env,z,y,f,h,_ = parent.base.inputs(site,receipts)
    for k in ('field','hour','birth','key'):
        np.testing.assert_equal(packet[k],env[k])
    a = packet['pred'][:,list(packet['names']).index('maturity_constant')]
    n = len(y)
    p = b.load(previous(name))['phase']
    g = np.column_stack((p*(1-p),p*(1-p)*(p-.1)/(p+.1),z))
    units,index = np.unique(f,return_inverse=True)
    state,valid = states(g[:n],y,f[:n],h[:n],units)
    future = ((h[n:]-48)//6).astype(int)
    assert h[n:].min()==48 and h[:n].max()==46 and future.max()==3
    return state,valid,dict(g=g[n:],a=a,ids=index[n:],block=future,units=units,
                            packet={k:packet[k] for k in ('field','hour','birth','key')})


def estimate(state,valid,common,full,g,a,ids,block,units,packet):
    within = transitions(state,valid)
    deltas = []
    for mode in MODES:
        matrix = {'complete':full,'local':within}.get(mode,common)
        predicted = project(state,valid,matrix,mode)
        if mode=='rotate':
            predicted = np.roll(predicted,1,axis=0)
        if mode=='phase':
            predicted[:,:,2:] = 0.
        if mode=='neural':
            predicted[:,:,:2] = 0.
        change = np.sum(predicted[ids,block]*g,axis=1)
        deltas.append(-change if mode=='reverse' else change)
    pred = parent.adjust(a[:,None],np.column_stack(deltas))
    assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
    return dict(names=NAMES,pred=pred,units=units,state=state,valid=valid,common=common,
                full=full,within=within,**packet)


def issue(pin):
    prior = freeze(pin)
    attention = parent.freeze(prior['lock'])
    analogue = parent.parent.freeze(attention['lock'])
    _,receipts = parent.parent.parent.freeze(analogue['lock'])
    panels = {site:prepare(site,prior,receipts) for site in b.SITES}
    state,valid = (np.concatenate([v[k] for v in panels.values()]) for k in (0,1))
    common = transitions(state,valid)
    full = transitions(state,valid,True)
    start,files = 0,{}
    for site,(x,y,features) in panels.items():
        ix = slice(start,start+len(x))
        packet = estimate(x,y,common[ix],full[ix],**features)
        start += len(x)
        assert len(packet['pred'])==b.SITES[site][0]
        stamp = store_npz(HOME/(site+'.npz'),**packet)
        files[site] = dict(file=stamp,queries=len(packet['pred']),units=len(x),active=int(y.sum()))
        print(site,files[site],flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1010,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
