"""1000. Fit a calibration local to each issue image using pilot frame moments."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist

from scripts import systems_division_residuals as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_pilot as phase
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-analogues'
PLAN = 'e680bea548ea034421f7a0c5c96f5be4a7dfb3a575cb87747d8c5b07d5518685'
PRIOR = '3868b2e99b19213b73d8b9af6b807c4a027a159b614081685852e338ea327241'
SCORES = '5c09c1ed8ccad2b5ec748bf3f9255ed044cc3e38180f90dcb9888a37e4160d44'
MODES = ('observations','warnings','broad','sharp','reverse','level','cell','rotate','omit','joint')
NAMES = tuple('analogues_'+key for key in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_analogues_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    return old,parent.freeze(old['lock'])


def distances(pilot,current):
    center = pilot.mean(0)
    scale = np.maximum(1.e-6,pilot.std(0))
    def standard(x):
        return np.clip((x-center)/scale,-4.,4.)
    return cdist(standard(current),standard(pilot),'sqeuclidean')/pilot.shape[1]


def moments(x,y,frames):
    # For equal weights inside each frame, accumulate X'X and X'y just once.
    return np.stack([np.r_[(x[ix].T@np.column_stack((x[ix],y[ix]))).ravel(),len(ix)]
                     for ix in frames])


def solve(w,stats):
    blocks = w@stats
    d = int(np.sqrt(stats.shape[1]-1))
    gram = blocks[:,:-1].reshape(-1,d,d+1)
    ridge = blocks[:,-1]/stats[:,-1].sum()
    return np.linalg.solve(gram[:,:,:d]+ridge[:,None,None]*np.eye(d),gram[:,:,d:])[:,:,0]


def fit(z,y,f,h,a,x,p):
    n = len(y)
    assert h[:n].max()+2<=h[n:].min() and len(f)==len(x)==len(p)==n+len(a)
    pilot,current = images(f[:n],h[:n]),images(f[n:],h[n:])
    order = np.concatenate(current)
    inverse = np.empty(len(order),int)
    inverse[order] = np.repeat(np.arange(len(current)),list(map(len,current)))
    frames = pilot+[n+ix for ix in current]
    obs = np.c_[np.log1p(x[:,1]),x[:,[2,15,16]],np.abs(x[:,17:19]),x[:,23]]
    risk = np.sqrt(np.column_stack((p,p[:,None]+z)).clip(0,1))
    visible = np.column_stack((obs,risk))
    means = np.stack([visible[ix].mean(0) for ix in frames])
    def distance(v):
        return distances(v[:len(pilot)],v[len(pilot):])
    left = distance(np.column_stack((np.log(list(map(len,frames))),means[:,:7])))
    right = distance(means[:,7:])
    d = (left+right)*.5
    low,high = parent.decompose(z,f,h)
    count,local = parent.decompose(y,f[:n],h[:n])
    xi = [(low,count),(high,local)]
    stats = [moments(v[:n],r,pilot) for v,r in xi]
    starts = np.array([ix[0] for ix in pilot])
    _,index,size = np.unique(f[:n],return_inverse=True,return_counts=True)
    wt = 1./size[index[starts]]
    def project(coefficients,design):
        return (coefficients[inverse]*design[n:]).sum(1)
    adjustments = {}
    diagnostics = {}
    for key,metric in [('observations',left),('warnings',right),('broad',d/2),
                       ('sharp',2*d),('reverse',-d/2),('uniform',0*d),('joint',d)]:
        w = np.exp(-metric)*wt
        beta,gamma = [solve(w,s) for s in stats]
        diagnostics[key] = np.stack((beta,gamma))
        level,cell = project(beta,low),project(gamma,high)
        adjustments[key] = level+cell
    # Keep the matched weights explicit so the diagnostics never depend on loop order.
    w = np.exp(-d)*wt
    beta,gamma = diagnostics['joint']
    level,cell = project(beta,low),project(gamma,high)
    mass = w*stats[0][:,-1]
    mass /= mass.sum(1,keepdims=True)
    diagnostics['early'] = mass[:,h[starts]<36].sum(1)
    diagnostics['effective'] = 1./(mass**2).sum(1)
    omit = np.stack([solve(w,moments(v[:n,1:],r,pilot)) for v,r in xi])
    diagnostics['omit'] = omit
    rotate = cell.copy()
    for ix in current:
        rotate[ix] = cell[np.roll(ix,1)]
    adjustments.update(level=level,cell=cell,rotate=level+rotate,
                       omit=project(omit[0],low[:,1:])+project(omit[1],high[:,1:]))
    cap = np.minimum(a,1.-a)/2
    return {k:a+.5*delta.clip(-cap,cap) for k,delta in adjustments.items()},diagnostics


def issue(pin):
    previous,receipts = freeze(pin)
    files = {}
    for site in b.SITES:
        name = site+'.npz'
        issued = b.load(b.checked(parent.HOME/name,previous['sites'][site]['file']))
        env,z,y,f,h,a = parent.inputs(site,receipts)
        for k in ('field','hour','key','birth'):
            np.testing.assert_equal(issued[k],env[k])
        p = b.load(phase.previous(name))['phase']
        x,fields,lag,_,key = b.inputs(site)
        mask = x[:,0]>=24
        np.testing.assert_equal(h,x[mask,0])
        np.testing.assert_equal(fields[mask],f)
        np.testing.assert_equal(key,issued['key'])
        np.testing.assert_equal(y,(lag[mask[:len(lag)]]>0)-p[:len(y)])
        estimates,diag = fit(z,y,f,h,a,x[mask].astype(float),p)
        np.testing.assert_allclose(estimates['uniform'],issued['pred'][:,1],rtol=0.,atol=2.e-11)
        pred = np.column_stack([estimates[k] for k in MODES])
        assert len(a)==b.SITES[site][0] and pred.min()>=0 and pred.max()<=1
        packet = {k:env[k] for k in ('field','hour','key','birth')}
        stamp = store_npz(HOME/name,names=NAMES,pred=pred,**packet,**diag)
        files[site] = dict(file=stamp,pilot=len(y),queries=len(a),frames=len(diag['early']),
                           early=float(diag['early'].mean()),effective=float(diag['effective'].mean()))
        print(site,files[site],flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1000,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
