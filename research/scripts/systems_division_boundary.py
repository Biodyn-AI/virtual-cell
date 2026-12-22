"""1014. Separate shared image boundary movement from intrinsic area changes."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scripts import systems_division_neighborhood as geo
from scripts import systems_division_transfer as parent
from scripts import systems_division_renewal as b
from scripts.systems_division_pilot import previous
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-boundary'
PLAN = 'f5cde7440a1d1d4802fba8f310fe381053956b6ed50ffdbb0038bbc4f0149537'
PRIOR = 'fc92b5568e9d5984aee6b044f77afa0291a289b127be8c1c22c63838db8e9337'
SCORES = '6bf4e2f4011aaea09a9c321643f9c63fa23332ec07a736d9a270adc61375c6dc'
GEOMETRY = '424257737deced1a3c726f6cda4b4390543ab1b67fcfdc8a2459ad6671d3c4d4'
FITS = ('diagonal','uniform','quarter','quadruple','rotate','direct','latest','joint')
MODES = (*FITS[:-1],'reverse','twice','common','joint')
NAMES = tuple('boundary_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_boundary_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    parent.freeze(old['lock'])
    geo.freeze(GEOMETRY)
    return old


def exchange(area,change,centers):
    """Proportional change attributed to edge noise. One interval in one image."""
    radius = np.sqrt(area/np.pi)
    dist2 = cdist(centers,centers,'sqeuclidean')
    weight = np.sqrt(np.outer(area,area))*np.exp(-.5*dist2/(radius[:,None]+radius)**2)
    np.fill_diagonal(weight,0.)
    degree = weight.sum(1)
    laplace = np.diag(degree)-weight
    n = len(area)
    uniform = (n*np.eye(n)-1.)*(degree.sum()/max(n*(n-1),1))
    # The independent approximation allows unexplained net gains and losses.
    changes = [solve(np.diag(area)+matrix,change,assume_a='pos')
               for matrix in (laplace,uniform,.25*laplace,4*laplace)]
    changes.insert(1,change/(area+degree))
    return (change/area)[:,None]-np.column_stack(changes)


def observations(site):
    x,f,keys,xy,delta,_,lag,_ = geo.read(site)
    item = 'history_'+site+'.npz'
    history = geo.parent.parent
    digest = b.manifest(history.HISTORY/'SHA256SUMS',history.SEQUENCE)[item]
    with np.load(b.checked(history.HISTORY/item,digest),allow_pickle=False) as archive:
        clock = archive['hour']
        rows = np.flatnonzero((clock>=24)&(clock%2==0))
        for key,value in [('hour',x[:,0]),('field',f),('key',keys)]:
            np.testing.assert_equal(archive[key][rows],value)
        seq = archive['seq'][rows,:5].astype(float)
        assert archive['mask'][rows,:5].all()
    np.testing.assert_equal(seq[:,:,2:],delta)
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    assert x[:len(lag),0].max()==46 and x[len(lag):,0].min()==48
    p = b.load(previous(site+'.npz'))['phase'].astype(float)
    assert p.shape==(len(f),) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    return x,f,keys,xy,seq,lag,p


def signals(x,f,xy,seq):
    center = xy[:,None]-seq[:,:,2:]*np.exp((x[:,15]-x[:,13])/2)[:,None,None]
    area = np.exp(seq[:,:,0])
    average = .5*(area[:,:4]+area[:,1:])
    change = area[:,:4]-area[:,1:]
    midpoint = .5*(center[:,:4]+center[:,1:])
    signal = np.empty((len(x),4,6))
    for ix in images(f,x[:,0]):
        for t in range(4):
            signal[ix,t,:5] = exchange(average[ix,t],change[ix,t],midpoint[ix,t])
        signal[ix,:,5] = np.roll(signal[ix,:,0],1,axis=0)
    assert np.isfinite(signal).all()
    return signal,change/average,seq[:,:4,1]-seq[:,1:,1]


def residual(adjustment,features,n):
    x = adjustment[:n]
    fit = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@features[:n])
    return features-adjustment@fit


def design(panel,mode):
    x,p,n,signal,area,shape = panel
    col = dict(diagonal=1,uniform=2,quarter=3,quadruple=4,rotate=5).get(mode,0)
    z = np.clip(10*signal[:,:,col],-3.,3.)
    a,s = (np.clip(10*v,-3.,3.) for v in (area,shape))
    w = (p*(1-p))[:,None]
    risk = ((p-.1)/(p+.1))[:,None]
    terms = np.stack((z,abs(z),z*a,z*s,z*risk),axis=2)
    features = w*terms.reshape(len(p),20)
    if mode=='direct':
        return features
    if mode=='latest':
        features = features[:,:5]
    delta = np.column_stack((a,s))
    controls = np.column_stack((np.ones(len(x)),x[:,2],(x[:,1]/12).clip(0,2),risk,
                                x[:,13:15],delta,abs(delta),delta**2))
    return residual(w*controls,features,n)


def pool(features,errors):
    """Build the normal equations from the repeated blocks of the shared design."""
    d = features[0].shape[1]
    gram = np.diag(np.repeat([50.]+[200.]*len(features),d))
    rhs = np.zeros(len(gram))
    for i,(x,y) in enumerate(zip(features,errors),1):
        block = np.r_[0:d,i*d:(i+1)*d]
        gram[np.ix_(block,block)] += np.tile(x.T@x,(2,2))
        rhs[block] += np.tile(x.T@y,2)
    return np.linalg.solve(gram,rhs).reshape(-1,d)


def prepare(site,prior):
    x,f,keys,xy,seq,lag,p = observations(site)
    n = len(lag)
    packet = b.load(b.checked(parent.HOME/(site+'.npz'),prior['sites'][site]['file']))
    np.testing.assert_equal(packet['names'],parent.NAMES)
    ids = dict(field=f[n:],hour=x[n:,0],birth=x[n:,2],key=keys[n:])
    for name,value in ids.items():
        np.testing.assert_equal(value,packet[name])
    signal,area,shape = signals(x,f,xy,seq)
    print(site,len(lag),len(x)-n,flush=True)
    return (x,p,n,signal,area,shape),(lag>0)-p[:n],packet['pred'][:,-1],ids


def issue(pin):
    prior = freeze(pin)
    panels,errors,bases,keys = zip(*(prepare(site,prior) for site in b.SITES))
    shifts = [{} for _ in panels]
    fits = {}
    for mode in FITS:
        matrix = [design(panel,mode) for panel in panels]
        beta = pool([v[:len(y)] for v,y in zip(matrix,errors)],errors)
        fits['fit_'+mode] = beta
        for i,(features,y) in enumerate(zip(matrix,errors)):
            query = features[len(y):]
            shifts[i][mode] = query@(beta[0]+beta[i+1])
            if mode=='joint':
                shifts[i].update(reverse=-shifts[i][mode],twice=shifts[i][mode],common=query@beta[0])
    files = {}
    for site,panel,a,ids,delta in zip(b.SITES,panels,bases,keys,shifts):
        pred = parent.parent.adjust(a[:,None],np.column_stack([delta[k] for k in MODES]))
        pred[:,MODES.index('twice')] = 2*pred[:,-1]-a
        assert pred.shape==(b.SITES[site][0],len(NAMES)) and np.isfinite(pred).all()
        assert pred.min()>=0 and pred.max()<=1
        stamp = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,signals=panel[3],**ids,**fits)
        files[site] = dict(file=stamp,queries=len(a),pilot=panel[2])
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1014,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,geometry=GEOMETRY)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
