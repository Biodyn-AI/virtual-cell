"""1007. Panel-specific departures from shared cell-state-dependent calibration."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_attention as parent
from scripts import systems_division_residuals as base
from scripts import systems_division_renewal as b
from scripts.systems_division_pilot import previous
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-maturity'
PLAN = '081793febff1bf6c5e082978bf12c1bd951cd642478ed683420a208bc3c857f5'
PRIOR = '667415a154686ae72d8c1e158e22f511b7a142e009a48106fe7d761e94f8a152'
SCORES = '3d6bf7bb0c13dc0c044702d43e7db3b50bb78c4d44a8f33155c94f0e625d4100'
FITS = ('local','global','constant','no_birth','no_phase','pooled','early','late','joint')
MODES = (*FITS[:-1],'level','rotate','joint')
NAMES = tuple('maturity_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_maturity_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    parent.freeze(old['lock'])
    return old


def design(z,x,p):
    birth = 2*x[:,2]-1.
    age = np.clip(x[:,1]/12.-1.,-1.,1.)
    risk = (p-.1)/(p+.1)
    factors = np.column_stack([birth,age,x[:,6],risk,birth*risk,age*risk])
    return np.column_stack([z,(.5*factors[:,:,None]*z[:,None]).reshape(len(x),-1)])


def weights(f,h,mode):
    early = h<36
    mask = early if mode=='early' else ~early if mode=='late' else np.ones(len(h),bool)
    _,index,count = np.unique(f[mask],return_inverse=True,return_counts=True)
    wt = np.zeros(len(h))
    wt[mask] = 1./count[index]
    if mode!='pooled':
        wt[early] *= 4.
    return wt*(mask.sum()/wt.sum())


def moments(x,y,w):
    return (x.T*w)@x,x.T@(w*y)


def learn(terms,mode):
    # Eliminate the local coefficients before fitting the common component.
    I = np.eye(len(terms[0][1]))
    local = [np.linalg.solve(g+I,np.column_stack([g,v])) for g,v in terms]
    if mode=='global':
        shared = np.linalg.solve(I+sum(g for g,_ in terms),sum(v for _,v in terms))
        return np.tile(shared,(len(terms),1))
    common = np.zeros(len(I))
    if mode!='local':
        common = np.linalg.solve(I+sum(a[:,:-1] for a in local),sum(a[:,-1] for a in local))
    return np.stack([common+a[:,-1]-a[:,:-1]@common for a in local])


def adjust(a,delta):
    bound = .5*np.minimum(a,1.-a)
    return a+.5*delta.clip(-bound,bound)


def prepare(site,receipts):
    env,z,y,f,h,a = base.inputs(site,receipts)
    x,fields,lag,_,key = b.inputs(site)
    p = b.load(previous(site+'.npz'))['phase']
    mask = x[:,0]>=24
    np.testing.assert_equal(fields[mask],f)
    np.testing.assert_equal(x[mask,0],h)
    np.testing.assert_equal(key,env['key'])
    n = len(y)
    np.testing.assert_equal(y,(lag[mask[:len(lag)]]>0)-p[:n])
    assert np.isin(x[mask,2],[0,1]).all() and np.isin(x[mask,6],[0,1]).all()
    matrix = design(z,x[mask].astype(float),p)
    level,cell = base.decompose(matrix,f,h)
    mu,dev = base.decompose(y,f[:n],h[:n])
    pairs = []
    for features,response in [(level,mu),(cell,dev)]:
        fits = {k:moments(features[:n],response,weights(f[:n],h[:n],k))
                for k in ('joint','pooled','early','late')}
        pairs.append((fits,features[n:].copy()))
    packet = {k:env[k] for k in ('field','hour','birth','key')}
    return pairs,a,packet,n


def estimate(panels):
    estimates = [{} for _ in panels]
    coeff = [[] for _ in panels]
    for mode in FITS:
        blocks = {'constant':[0],'no_birth':[0,4],'no_phase':[0,1,2,3]}.get(mode,range(7))
        take = np.arange(35).reshape(7,5)[list(blocks)].ravel()
        pieces = []
        for j in range(2):
            terms = []
            for pairs,_,_,_ in panels:
                stats = pairs[j][0]
                G,r = stats.get(mode,stats['joint'])
                terms.append((G[np.ix_(take,take)],r[take]))
            fitted = np.zeros((len(panels),35))
            fitted[:,take] = learn(terms,mode)
            pieces.append(fitted)
        for i,(pairs,a,packet,_) in enumerate(panels):
            coeff[i].append([k[i] for k in pieces])
            level,cell = [pairs[j][1]@pieces[j][i] for j in range(2)]
            estimates[i][mode] = adjust(a,level+cell)
            if mode=='joint':
                rotated = cell.copy()
                for ix in images(packet['field'],packet['hour']):
                    rotated[ix] = np.roll(cell[ix],1)
                estimates[i]['level'] = adjust(a,level)
                estimates[i]['rotate'] = adjust(a,level+rotated)
    return estimates,coeff


def issue(pin):
    old = freeze(pin)
    analogue = parent.freeze(old['lock'])
    _,receipts = parent.parent.freeze(analogue['lock'])
    panels = [prepare(site,receipts) for site in b.SITES]
    bank,coef = estimate(panels)
    files = {}
    for i,site in enumerate(b.SITES):
        _,a,packet,n = panels[i]
        pred = np.column_stack([bank[i][k] for k in MODES])
        assert len(a)==b.SITES[site][0] and pred.min()>=0 and pred.max()<=1
        stamp = store_npz(HOME/(site+'.npz'),names=NAMES,pred=pred,fits=FITS,coef=coef[i],**packet)
        files[site] = dict(file=stamp,pilot=n,queries=len(a))
        print(site,files[site],flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1007,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
