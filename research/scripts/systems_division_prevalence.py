"""987. A beta prior for the fraction of cells about to divide in an image."""
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit,roots_jacobi,softmax
from scripts import systems_division_duel as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_pilot as calibration
from scripts.repeat_live_observation import images
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-prevalence'
PLAN = '9ece9d335c98526a910e3cf46aa2a2da038f28c7861553ed0a4e6fc8e3f5fb18'
PRIOR = 'ae38634c04d0b37c648880043597c0d1b653e3b517ab1c3fde00ee3c8493959b'
MODES = ('k16','k256','unshrunk','fixed','reverse','anchor','rows','phase','empirical','mean','joint')
NAMES = tuple('prevalence_'+k for k in MODES)


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_prevalence_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


@lru_cache(maxsize=2048)
def quadrature(n,pi,k):
    # For x=2 theta - 1 the exponent of (1-x) is the second beta shape minus one.
    x,w = roots_jacobi(n//2+1,k*(1.-pi)-1,k*pi-1)
    return (x+1.)/2,np.log(w)


def posterior(s,pi,k):
    theta,prior = quadrature(len(s),pi,k)
    success = s[:,None]*(theta/pi)
    marginal = success+(1.-s[:,None])*((1.-theta)/(1.-pi))
    weight = softmax(prior+np.log(marginal).sum(0))
    return (weight*(success/marginal)).sum(1)


def shift(s,groups,pi,k,mean=False):
    delta = np.empty_like(s)
    for ix in groups:
        a = s[ix]
        if mean:
            center = a.mean()
            target = posterior(np.full_like(a,center),pi,k)[0]
            updated = expit(logit(a)+logit(target)-logit(center))
        else:
            updated = posterior(a,pi,k)
        delta[ix] = updated-a
    return delta


def step(f,p,y,delta):
    wt = parent.weights(f)
    z = ((wt*delta)@(y-p)+.025)/((wt*delta)@delta+.1)
    return float(np.clip(z,0.,1.))


def allocation(a):
    k = (len(a)+19)//20
    level = np.sort(a)[-k]
    tied,above = a==level,a>level
    return above+tied*((k-above.sum())/tied.sum())


def estimate(f,h,y,p,a,anchor,rows):
    n = len(y)
    b.require(h[:n].max()==46 and h[n:].min()==48 and len(f)==len(a)+n,'Time boundary')
    pilot = images(f[:n],h[:n])
    groups = images(f[n:],h[n:])
    pi = (y.sum()+.5)/(n+1)
    weights,out = {},{}
    for key,k,ref in [('k16',16,pi),('k256',256,pi),('empirical',64,p[:n].mean()),('joint',64,pi)]:
        delta = shift(p[:n],pilot,ref,k)
        z = step(f[:n],p[:n],y,delta)
        weights[key] = z
        change = shift(a,groups,ref,k)
        out[key] = a+z*change
    out.update(unshrunk=a+change,fixed=a+.25*change,reverse=np.clip(a-z*change,0.,1.),
               mean=a+z*shift(a,groups,pi,64,True))
    for key,s in [('anchor',anchor),('rows',rows),('phase',p[n:])]:
        out[key] = s+z*shift(s,groups,pi,64)
    new = out['joint']
    changed = 0
    for ix in groups:
        if not np.array_equal(allocation(a[ix]),allocation(new[ix])):
            changed += 1
        ordered = ix[np.argsort(a[ix])]
        b.require((np.diff(new[ordered])>=-1.e-14).all(),'Order reversal')
    meta = dict(weights=weights,pi=pi,from_mass=a.sum(),to_mass=new.sum(),
                changed=changed,images=len(groups))
    return np.column_stack([out[key] for key in MODES]),meta


def issue(pin):
    freeze(pin)
    files = {}
    for site in b.SITES:
        src = b.load(previous(site+'.npz'))
        x,f,lag,_,key = b.inputs(site)
        phase = b.load(calibration.previous(site+'.npz'))
        y = lag[x[:len(lag),0]>=24]>0
        use = x[:,0]>=24
        for k,v in [('key',key),('field',f[len(lag):]),('hour',x[len(lag):,0]),('birth',x[len(lag):,2])]:
            np.testing.assert_equal(src[k],v)
            np.testing.assert_equal(phase[k],v)
        np.testing.assert_equal(src['names'],parent.NAMES)
        base = src['pred'][:,-1]
        rows = src['pred'][:,parent.NAMES.index('duel_rows')]
        matrix,note = estimate(f[use],x[use,0],y,phase['phase'],base,src['base'],rows)
        b.require(((matrix>=0)&(matrix<=1)).all() and len(matrix)==b.SITES[site][0],'Score bounds')
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=matrix,base=base,names=NAMES,**{k:src[k] for k in ('field','hour','birth','key')})
        files[site] = dict(file=b.digest(path),pilot=len(y),events=int(y.sum()),queries=len(key),**note)
        print(site,note,flush=True)
    freeze(pin)
    for site,r in files.items():
        b.checked(HOME/(site+'.npz'),r['file'])
    note = dict(study=987,lock=pin,names=NAMES,sites=files,prior=PRIOR)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
