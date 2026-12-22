"""Exploratory 1077 transfer of an externally fitted phenotype score."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scripts import division1077 as m
from scripts import division1077_verify as previous
from scripts import systems_division_renewal as b

OUT = m.HOME/'transfer'
PLAN = '2619c071ea041623edb849dd08b6c878a88a7d5e970d6d8953c7e69304a1b8b6'
VERIFY = '13e17426c01eba17a6fe4a60fb0ca691bc02b952fbc6a30d5c489d348f31f0ee'
FITS = ['shuffled','linear','raw','logistic','local','joint']
NAMES = ['marker1077_'+k for k in (*FITS[:-1],'reverse','full','start')]+['marker1077']


def design(x,linear):
    z = x.astype(float)
    if linear:
        return np.c_[np.ones(len(z)),z]
    i,j = np.triu_indices(14)
    return np.c_[np.ones(len(z)),z,z[:,i]*z[:,j]]


def logistic(x,y):
    penalty = np.diag(np.r_[.1,np.full(x.shape[1]-1,16.)])
    beta = np.zeros(x.shape[1])
    for _ in range(16):
        p = expit(x@beta)
        grad = x.T@(p-y)+penalty@beta
        beta -= np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+penalty,grad)
    assert np.max(abs(x.T@(expit(x@beta)-y)+penalty@beta))<1.e-7
    return beta


def features(r,birth,marker,n,project):
    t = (r-.1)/(r+.1)
    born = 2.*birth-1.
    h = np.column_stack((np.ones(len(t)),t,t*t,t**3,born,t*born))
    w = r[:n]*(1.-r[:n])
    z = h[:n].T*w
    coef = np.linalg.solve(z@h[:n]+.1*np.eye(6),z@marker[:n]) if project else np.zeros(6)
    u = marker-h@coef
    return np.c_[u,t*u,born*u],coef


def system(x,r,y,logistic):
    v = x*(r*(1-r))[:,None]
    return (x.T@v,x.T@(y-r)) if logistic else (v.T@v,v.T@(y-r))


def markers(s,aux_models):
    arrays = np.vstack([aux_models['joint'],aux_models['shuffled']]).T
    values = np.vstack([design(s['z'][sl],False)@arrays for sl in m.old.batches(len(s['z']))])
    linear = design(s['z'],True)@aux_models['linear']
    return dict(joint=values[:,0].clip(-8,8)/4,shuffled=values[:,1].clip(-8,8)/4,linear=linear.clip(-8,8)/4)


def prepare(site,s,models):
    path = '2026-12-14-division-live-history/'+site+'/pilot.npz'
    with np.load(b.checked(b.BASE/path,m.last.origin.source(site)[path])) as f:
        x = f['x']
        rows = np.isin(x[:,0],np.arange(24,48,2))
        np.testing.assert_array_equal(x[rows,0],s['hour'])
        np.testing.assert_array_equal(f['field'][rows],s['field'])
        born = np.r_[x[rows,2],s['ids']['birth']]
    r = np.r_[expit(s['offset']),s['start']]
    return dict(n=s['n'],r=r,birth=born,values=markers(s,models),y=s['y'],ids=s['ids'],shifts=[])


def calibrate(samples,mode):
    systems,betas,projections = [],[],[]
    largest = max(s['n'] for s in samples.values())
    for s in samples.values():
        n,r = s['n'],s['r']
        marker = s['values'].get(mode,s['values']['joint'])
        x,coef = features(r,s['birth'],marker,n,mode!='raw')
        projections.append(coef)
        a,beta = system(x[:n],r[:n],s['y'],mode=='logistic')
        weight = np.sqrt(largest/n)
        systems.append((weight*a,weight*beta))
        s['x'] = x[n:]
    pooled = np.sum([a for a,_ in systems],0),np.sum([z for _,z in systems],0)
    for s,local in zip(samples.values(),systems,strict=True):
        a,rhs = local if mode=='local' else pooled
        beta = np.linalg.solve(a+8*np.eye(3),rhs)
        assert np.max(abs(a@beta+8*beta-rhs))<1.e-8
        betas.append(beta)
        p = s['r'][s['n']:]
        cap = .5*np.minimum(p,1.-p)
        change = (p*(1.-p)*(s.pop('x')@beta)).clip(-cap,cap)
        s['shifts'].append(change)
    return {mode+'_projection':np.array(projections),mode+'_fit':np.array(betas)}


def issue(pin):
    m.freeze('frozen',previous.MODEL)
    m.freeze('transfer',pin)
    b.checked(Path('docs/division1077_transfer_plan.md'),PLAN)
    receipt = json.loads(b.checked(m.HOME/'verification.json',VERIFY).read_text())
    assert receipt['scores']==previous.SCORES
    OUT.mkdir()
    aux = m.auxiliary()
    models = {k:logistic(design(aux['z'],k=='linear'),aux['shuffled' if k=='shuffled' else 'y'])
              for k in ('joint','shuffled','linear')}
    samples = {site:prepare(site,s,models) for site,s in m.load().items()}
    for mode in FITS:
        models.update(calibrate(samples,mode))
    with (OUT/'model.npz').open('xb') as f:
        np.savez(f,**models)
    sites = {}
    for site,s in samples.items():
        start = s['r'][s['n']:]
        delta = np.column_stack(s['shifts'])
        joint = delta[:,-1]
        pred = np.c_[start[:,None]+.5*delta[:,:5],start-.5*joint,start+joint,start,start+.5*joint]
        assert pred.shape==(len(start),len(NAMES)) and ((pred>=0)&(pred<=1)).all()
        file = OUT/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**s['ids'],pred=pred,names=NAMES)
        sites[site] = dict(file=b.digest(file),queries=len(start))
    m.freeze('transfer',pin)
    record = dict(study=1077,exploratory=True,prior=previous.RELEASE,review=VERIFY,plan=PLAN,
                  lock=pin,model=b.digest(OUT/'model.npz'),sites=sites,names=NAMES)
    print(m.old.save(OUT/'issued.json',record))


if __name__=='__main__':
    issue(sys.argv[1])
