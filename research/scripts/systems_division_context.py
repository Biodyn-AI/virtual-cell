"""932. Infer local calibration drift from earlier warnings and visible counts."""
from pathlib import Path
import json
import resource
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit, softmax

from scripts import systems_division_history as parent
from scripts import systems_division_renewal as b
from scripts.systems_division_trajectories import SOURCES

HOME = b.BASE/'2026-12-19-systems-division-context'
PLAN = '424b2c4274f878f81446325a69627c507b3df97dddc181e386af33d256c940ba'
PRIOR = '896aabe6277090ffc5c65c3bea0d747c74e38cd63ef83b6039bdd27ea27ab8f8'
MODES = ('ctx_frequency','ctx_single','ctx_latest','ctx_lag','context_odds')
NAMES = ('ctx_anchor',*MODES[:-1],'ctx_fixed','ctx_phase','ctx_equal',MODES[-1])
BASES = ('stage_no_lineage','vector_raw','blend_boost','hist_race')
require = b.require


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_context_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


def inputs(site):
    packet = parent.context(site)
    n = len(packet['calibration'])
    equal = np.testing.assert_array_equal
    columns = []
    release = json.loads(previous('issued.json').read_text())
    require(release['study']==922 and release['lock']==b.digest(previous('frozen.sha256')),
            'Parent receipt')
    for name in BASES:
        if name=='hist_race':
            path = previous(site+'.npz')
            b.checked(path,release['sites'][site]['file'])
            item = b.load(path)
            equal(item['names'],parent.NAMES)
            columns.append(item['pred'][:,parent.NAMES.index(name)])
        else:
            folder,sha = SOURCES['blend_local' if name=='blend_boost' else name]
            root = b.BASE/('2026-12-17-'+folder)
            file = 'history_'+site+'.npz'
            item = b.load(b.checked(root/file,b.manifest(root/'SHA256SUMS',sha)[file]))
            columns.append(item['prob'][:,item['names'].tolist().index(name)])
        for k in ('key','hour','field'):
            equal(item[k],packet[k][n:])
    return packet,np.column_stack(columns)


def odds(p):
    return logit(np.clip(p,1.e-8,1.-1.e-8))


def posterior(z,mode):
    """Match the three disjoint trailing windows separately in each recording."""
    require(mode in MODES,'Unknown mode')
    x = z['x']
    field,hour = z['field'],z['hour']
    require(np.array_equal(x[:,0],hour) and hour.min()>=24 and hour.max()<=70
            and not np.any(hour%2),'Invalid issue clock')
    clocks,first,image = np.unique(np.c_[field,hour],axis=0,return_index=True,return_inverse=True)
    require(np.array_equal(x[:,9:11],x[first[image],9:11]),'Inconsistent count or rate')
    count = np.rint(np.exp(x[first,9].astype(float)))
    rates = x[first,10].astype(float)
    require((rates>=0).all() and (count>=np.bincount(image)).all(),'Population or rate')
    index = {tuple(key):i for i,key in enumerate(clocks)}
    # Score the five-by-five grid on a whole image before looking up windows.
    grid = np.arange(-2,3,dtype=float)
    if mode=='ctx_single':
        states = np.column_stack((.6*grid,.6*grid))
        prior = -.5*grid**2
    else:
        ab = np.array([(a,c) for a in grid for c in grid])
        states = ab*np.array([.6,.4])
        prior = -.5*(ab**2).sum(1)
    p = z['prior'] if mode=='ctx_frequency' else z['p']
    logit_p = odds(p)
    strength = p/(p+.10)
    expected = np.empty((len(clocks),len(states)))
    expansion = count/np.bincount(image)
    for j,(u,v) in enumerate(states):
        shifted = expit(logit_p+u+(v-u)*strength)
        expected[:,j] = expansion*np.bincount(image,weights=shifted)
    evidence = np.broadcast_to(prior,expected.shape).copy()
    active = np.zeros(len(clocks),bool)
    windows = {'ctx_latest':(0,), 'ctx_lag':(1,2)}.get(mode,(0,1,2))
    for k in windows:
        rows = np.array([[index.get((unit,t-6*k-gap),-1) for gap in (6,4,2,0)] for unit,t in clocks])
        valid = (rows>=0).all(1)
        active |= valid
        rows = rows[valid]
        obs = (count[rows]@np.array([1.,2.,2.,1.]))*rates[rows[:,-1]]
        # Exclude warnings issued at a window's end. Those forecasts are pending.
        mu = expected[rows[:,:3]].sum(1)
        evidence[valid] += .5**k*(obs[:,None]*np.log(mu)-mu)
    mean = softmax(evidence,axis=1)@states
    mean[~active] = 0.
    return mean[image]


def shift(p,uv):
    strength = p/(.1+p)
    return (1-strength)*uv[:,0]+strength*uv[:,1]


def adjust(p,uv,rho):
    return expit(odds(p)+rho*shift(p,uv))


def retention(z,uv):
    """Strictly convex scalar calibration on forward pilot rows only."""
    y = z['calibration']>=2
    n = len(y)
    hour = z['hour']
    require(n>0 and hour[:n].min()==24 and hour[:n].max()+2==48 and hour[n:].min()==48,
            'Invalid pilot split')
    _,idx,count = np.unique(z['field'][:n],return_inverse=True,return_counts=True)
    wt = n/(len(count)*count[idx])
    p = z['p'][:n]
    change = shift(p,uv[:n])
    logit_p = odds(p)
    def derivative(rho):
        residual = expit(logit_p+rho*change)-y
        return float((wt*change)@residual-2/rho+2/(1-rho))
    return brentq(derivative,1.e-9,1-1.e-9,xtol=1.e-14)


def estimate(z,columns):
    events = int((z['calibration']>=2).sum())
    n = len(z['calibration'])
    alpha = events/(events+256.)
    base = (1-alpha)*columns[:,:2].mean(1)+alpha*columns[:,2:].mean(1)
    values,fit,offsets = [base],{},[]
    for mode in MODES:
        uv = posterior(z,mode)
        rho = retention(z,uv)
        fit[mode] = rho
        offsets.append(uv)
        drift = uv[n:]
        if mode=='context_odds':
            values.extend([adjust(base,drift,.5),adjust(z['p'][n:],drift,rho),
                           adjust(columns.mean(1),drift,rho)])
        values.append(adjust(base,drift,rho))
    matrix = np.column_stack(values)
    require(matrix.shape==(len(z['p'])-n,len(NAMES)) and matrix.min()>=0 and matrix.max()<=1,
            'Invalid forecasts')
    note = dict(rows=n,events=events,queries=len(base),fraction=alpha,retention=fit)
    return matrix,np.stack(offsets),note


def issue(pin):
    freeze(pin)
    files = {}
    for site in b.SITES:
        z,columns = inputs(site)
        matrix,uv,info = estimate(z,columns)
        n = len(z['calibration'])
        path = HOME/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,key=z['key'][n:],field=z['field'][n:],hour=z['hour'][n:],birth=z['x'][n:,2],
                     pred=matrix,names=NAMES,base=columns,phase=z['p'][n:],offsets=uv)
        info['file'] = b.digest(path)
        files[site] = info
        print(site,info,flush=True)
        del z,columns,matrix,uv
    freeze(pin)
    for site,note in files.items():
        b.checked(HOME/(site+'.npz'),note['file'])
        require(note['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=932,lock=pin,prior=PRIOR,names=NAMES,sites=files,
                   peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('Issued',parent.save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
