"""944. Separate pilot support for rank and for the ordered probability profile."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import lsq_linear
from scripts import systems_division_recalibration as parent
from scripts import systems_division_renewal as b
from scripts import repeat_live_observation as observe

HOME = b.BASE/'2026-12-19-systems-division-pilot'
PLAN = '511467c3613185eb45b4a061e74f83c8c5254042f5f2940275898a912b80819c'
PRIOR = '0731529892db1324a367ee43f37e70fba03a7707e17933bf0304abd826111944'
NAMES = tuple('pilot_'+k for k in ('cell','free','field','mass','uncalibrated','direct',
                                   'reversed','local','support'))
BASES = parent.BASES
require = b.require


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_pilot_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


def boundary(h,lag):
    require(np.array_equal(np.unique(h[:len(lag)]),np.arange(2,48,2)) and
            np.array_equal(np.unique(h[len(lag):]),np.arange(48,72,2)),'Pilot boundary')


def policy(cell,field):
    # Separate evidence for exchanging positions from evidence about levels.
    guarded = (cell if cell>.5 else 0.,max(cell,field))
    return dict(cell=(cell,cell),free=(cell,max(cell,field)),field=(field,field),
                mass=guarded,reversed=(field,cell),support=guarded)


def coefficients(p,q,groups,wt,y,gate,support):
    design = np.empty((len(p),2))
    target = np.empty(len(p))
    for ix in groups:
        a = (1-gate)*p[ix]+gate*q[ix]
        order = np.argsort(-a,kind='stable')
        high = np.sort(p[ix])[::-1]
        gap = np.sort(q[ix])[::-1]-high
        design[ix] = gap[:,None]*parent.basis(len(ix))
        target[ix] = parent.tie_mean(a[order],y[ix][order])-high
    penalty = np.sqrt(4/(support*(1-support)))
    size = design.shape[1]
    x = np.vstack((np.sqrt(wt[:,None])*design,penalty*np.eye(size)))
    response = np.r_[np.sqrt(wt)*target,np.full(size,penalty*support)]
    fit = lsq_linear(x,response,bounds=(0,1),tol=1.e-12,method='bvls')
    require(fit.success and fit.optimality<1.e-8,'Nonstationary calibration')
    return fit.x.tolist()


def forecast(p,raw,f,h,y,base):
    n = len(y)
    require(h[:n].min()==24 and h[:n].max()==46 and h[n:].min()==48,'Calibration boundary')
    train = observe.images(f[:n],h[:n])
    images = observe.images(f[n:],h[n:])
    one = np.ones(n)
    wt = observe.weights(f[:n])
    def confidence(w):
        return parent.evidence(p[:n],y,w)[0]
    cell,field = confidence(one),confidence(wt)
    m = int(sum(y))
    fraction = m*m/(m*m+256**2)
    a = (1-fraction)*base[:,:2].mean(1)+fraction*base[:,2:4].mean(1)
    q = raw[:,0]*(1.-raw[:,1])
    other = .5*(q[n:]+base[:,4])
    params,columns = {},{}
    for mode,(gate,support) in policy(cell,field).items():
        beta = coefficients(p[:n],q[:n],train,wt if mode=='mass' else one,y,gate,support)
        params[mode] = beta
        columns[mode] = np.empty_like(a)
        order = (1-gate)*a+gate*other
        if mode=='support':
            columns['uncalibrated'] = np.empty_like(a)
            columns['direct'] = (1-cell)*a+cell*other
            columns['local'] = np.empty_like(a)
        for ix in images:
            levels = parent.profile(a[ix],other[ix],beta)
            columns[mode][ix] = parent.assign(order[ix],levels)
            if mode=='support':
                fixed = parent.profile(a[ix],other[ix],[support,support])
                columns['uncalibrated'][ix] = parent.assign(order[ix],fixed)
                u,v = p[ix+n],q[ix+n]
                columns['local'][ix] = parent.assign((1-gate)*u+gate*v,parent.profile(u,v,beta))
    scores = np.column_stack([columns[name.removeprefix('pilot_')] for name in NAMES])
    require(np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1,'Invalid output')
    return scores,dict(pilot=n,events=m,queries=len(a),cell=cell,field=field,parameters=params)


def issue(pin):
    freeze(pin)
    prior = json.loads(previous('issued.json').read_text())
    require(prior['study']==938 and prior['lock']==b.digest(previous('frozen.sha256')),'Wrong forecast')
    files = {}
    for site in b.SITES:
        x,f,lag,bank,key = b.inputs(site)
        h = x[:,0]
        boundary(h,lag)
        dataset = b.load(previous(site+'.npz'))
        b.checked(previous(site+'.npz'),prior['sites'][site]['file'])
        same = np.testing.assert_array_equal
        for col,val in [('key',key),('hour',h[len(lag):]),('field',f[len(lag):]),('names',parent.NAMES)]:
            same(dataset[col],val)
        # Reconstruct the training support of both forward blocks and the final one.
        for start,stop in [(24,36),(36,48),(48,72)]:
            fit = h[:len(lag)]+2<=start
            use = (h>=start)&(h<stop)
            m = (lag[fit]>0).sum()
            estimate = (16*m/fit.sum()+m*bank[use][:,[3,7]].mean(1))/(16+m)
            np.testing.assert_allclose(estimate,dataset['phase'][use[h>=24]],rtol=0.,atol=1.e-14)
        y = lag[h[:len(lag)]>=24]>0
        scores,note = forecast(dataset['phase'],dataset['raw'],f[h>=24],h[h>=24],y,dataset['base'])
        require(abs(note['field']-prior['sites'][site]['gate'])<1.e-12,'Registration mismatch')
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=scores,names=NAMES,**{k:dataset[k] for k in ('key','hour','field','birth','base')})
        note['file'] = b.digest(path)
        files[site] = note
        print(site,note,flush=True)
        del x,f,lag,bank,dataset,scores
    freeze(pin)
    for site,note in files.items():
        b.checked(HOME/(site+'.npz'),note['file'])
        require(note['queries']==b.SITES[site][0],'Missing forecast')
    note = dict(study=944,sites=files,names=NAMES,prior=PRIOR,lock=pin)
    print('Issued',parent.parent.parent.save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
