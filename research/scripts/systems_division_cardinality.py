"""976. Jointly predict how many divisions occur and which cells divide."""
import json
from pathlib import Path
import sys
import numpy as np
from numba import njit
from scipy.optimize import minimize, root
from scipy.special import expit,logit
from scripts import systems_division_neighborhood as parent
from scripts import systems_division_pilot as pilot
from scripts import systems_division_renewal as b
from scripts.repeat_live_observation import images
from scripts.systems_division_history import save
from scripts.systems_division_recalibration import assign


HOME = b.BASE/'2026-12-19-systems-division-cardinality'
PLAN = 'cf7e763623f2c803d93d89f7e15d4d71a5e107565e2462e26a33c81e5d536c5a'
PRIOR = '4e6ab186ce8c445e35bcc65f9f9e79ceffd4101fdd3180c0fa6d3ea37fc2abfe'
MODES = ('independent','direct','first','second','intercept','size','quarter','four',
         'reverse','common','order','levels','joint')
NAMES = tuple('cardinality_'+k for k in MODES)
FITS = dict(independent=(64,0,6),joint=(64,3,6),first=(64,1,6),second=(64,2,6),
            intercept=(64,3,1),size=(64,3,3),quarter=(16,3,6),four=(256,3,6),
            quarter_base=(16,0,6),four_base=(256,0,6))


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_cardinality_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


def odds(p):
    return logit(np.clip(p,.00001,.99999))


@njit
def law(logits,edges,increments):
    """Sum over split sets in linear time. The fourth state includes every count >=3."""
    n = len(logits)
    base = np.empty(n)
    out = np.empty(n)
    counts = np.empty((len(edges)-1,4))
    partition = np.empty(len(edges)-1)
    prefix = np.empty((n+1,4))
    for group in range(len(edges)-1):
        left,right = edges[group],edges[group+1]
        prefix[left,:] = 0.
        prefix[left,0] = 1.
        logz = 0.
        for i in range(left,right):
            logz += np.logaddexp(0.,logits[i])
            p = 1./(1.+np.exp(-logits[i]))
            base[i] = p
            prefix[i+1,0] = (1-p)*prefix[i,0]
            prefix[i+1,1] = (1-p)*prefix[i,1]+p*prefix[i,0]
            prefix[i+1,2] = (1-p)*prefix[i,2]+p*prefix[i,1]
            prefix[i+1,3] = prefix[i,3]+p*prefix[i,2]
        value = np.zeros(4)
        for j in range(3):
            value[j+1] = value[j]+increments[group,j]
        largest = value.max()
        value = np.exp(value-largest)
        counts[group] = prefix[right]*value
        mass = counts[group].sum()
        counts[group] /= mass
        partition[group] = logz+largest+np.log(mass)
        # Backwards expected tilt given the number of successes before the next row.
        for i in range(right-1,left-1,-1):
            total = 0.
            p = base[i]
            for j in range(4):
                after = value[min(3,j+1)]
                total += prefix[i,j]*after
                value[j] = (1-p)*value[j]+p*after
            out[i] = p*total/mass
    return out,counts,partition


def design(p,raw,f,h):
    q,g = raw.T
    z = (p+q*(1-g))*.5
    gap = p-q*(1-g)
    offset = odds(z)
    cell = np.column_stack((np.ones(len(z)),np.clip(offset/4,-2,2),gap/(.05+z),g))
    groups = images(f,h)
    order = np.concatenate(groups)
    edges = np.r_[0,np.cumsum(list(map(len,groups)))]
    def total(x):
        return np.add.reduceat(x[order],edges[:-1])
    mass = total(z)
    features = np.column_stack((np.ones(len(mass)),np.clip(np.log((np.diff(edges)+1)/50),-2,2),
                                mass/(1+mass),np.maximum.reduceat(z[order],edges[:-1])/(.01+mass),
                                total(z*g)/(.01+mass),total(gap)/(.1+mass)))
    return offset[order],cell[order],features,edges,order


def evaluate(w,design,k,j):
    offset,cell,features,edges,_ = design
    increments = np.zeros((len(features),3))
    increments[:,:k] = features[:,:j]@w[4:].reshape(k,j).T
    logits = offset+cell@w[:4]
    return logits,increments,*law(logits,edges,increments)


def objective(w,design,y,penalty,k,j):
    _,cell,features,edges,order = design
    logits,increments,p,dist,logz = evaluate(w,design,k,j)
    truth = y[order]
    steps = np.add.reduceat(truth,edges[:-1])[:,None]>=np.arange(1,k+1)
    loss = logz.sum()-truth@logits-(steps*increments[:,:k]).sum()+.5*penalty*(w@w)
    tail = np.cumsum(dist[:,::-1],axis=1)[:,2::-1]
    gradient = np.r_[cell.T@(p-truth),((tail[:,:k]-steps).T@features[:,:j]).ravel()]+penalty*w
    return loss,gradient


def fit(design,y,penalty,k,j):
    args = (design,y.astype(float),penalty,k,j)
    solved = minimize(objective,np.zeros(4+k*j),args=args,jac=True,method='BFGS',options={'gtol':1.e-7})
    w = solved.x
    if np.max(abs(solved.jac))>1.e-6:
        # Absolute likelihood can be too large for line search at a nearly stationary fit.
        w = root(lambda a:objective(a,*args)[1],w,tol=1.e-10).x
    loss,gradient = objective(w,*args)
    error = float(np.max(abs(gradient)))
    b.require(error<2.e-6 and np.isfinite(loss),'Stationarity')
    return dict(coefficients=w.tolist(),objective=float(loss),error=error)


def forecast(phase,raw,f,h,y,base):
    n = len(y)
    b.require(h[:n].max()==46 and h[n:].min()==48 and len(base)+n==len(f),'Pilot clock')
    train,query = [design(phase[t],raw[t],f[t],h[t]) for t in (slice(n),slice(n,None))]
    models,values,dist = {},{},{}
    for key,(penalty,k,j) in FITS.items():
        note = models[key] = fit(train,y,penalty,k,j)
        _,_,p,dist[key],_ = evaluate(np.array(note['coefficients']),query,k,j)
        values[key] = np.empty_like(p)
        values[key][query[-1]] = p
    predictions = dict(independent=values['independent'],direct=values['joint'])
    def change(key):
        reference = key+'_base' if key in ('quarter','four') else 'independent'
        return np.clip(odds(values[key])-odds(values[reference]),-np.log(4),np.log(4))
    for key in ('joint','first','second','intercept','size','quarter','four'):
        predictions[key] = expit(odds(base)+change(key))
    gap = change('joint')
    predictions['reverse'] = expit(odds(base)-gap)
    for key in ('common','order','levels'):
        predictions[key] = np.empty_like(gap)
    for ix in images(f[n:],h[n:]):
        p = predictions['joint'][ix]
        predictions['common'][ix] = expit(odds(base[ix])+gap[ix].mean())
        predictions['order'][ix] = assign(p,np.sort(base[ix])[::-1])
        predictions['levels'][ix] = assign(base[ix],np.sort(p)[::-1])
    counts = np.stack((dist['independent'],dist['joint']))
    matrix = np.column_stack([predictions[key] for key in MODES])
    b.require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Invalid probabilities')
    return matrix,models,counts


def inputs(site):
    x,f,lag,bank,key = b.inputs(site)
    h = x[:,0]
    pilot.boundary(h,lag)
    packet = b.load(pilot.previous(site+'.npz'))
    anchor = b.load(parent.parent.parent.previous(site+'.npz'))
    for col,val in [('key',key),('hour',h[len(lag):]),('field',f[len(lag):]),('birth',x[len(lag):,2])]:
        np.testing.assert_array_equal(packet[col],val)
        np.testing.assert_array_equal(anchor[col],val)
    np.testing.assert_array_equal(anchor['names'],pilot.NAMES)
    with np.load(pilot.previous(site+'_trees.npz')) as fits:
        for clock,stop in [(24,36),(36,48),(48,72)]:
            use = (h>=clock)&(h<stop)
            eligible = h[:len(lag)]+2<=clock
            for name,take in [('g',eligible),('q',eligible&(lag>=0))]:
                np.testing.assert_array_equal(fits[f'{clock}_{name}_rows'],np.flatnonzero(take))
            m = (lag[eligible]>0).sum()
            estimate = (16*m/eligible.sum()+m*bank[use][:,[3,7]].mean(1))/(16+m)
            np.testing.assert_allclose(estimate,packet['phase'][use[h>=24]],rtol=0.,atol=1.e-14)
    y = lag[h[:len(lag)]>=24]>0
    return packet['phase'],packet['raw'],f[h>=24],h[h>=24],y,anchor


def issue(pin):
    freeze(pin)
    files = {}
    for site in b.SITES:
        phase,raw,f,h,y,anchor = inputs(site)
        scores,models,counts = forecast(phase,raw,f,h,y,anchor['pred'][:,-1])
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=scores,names=NAMES,base=anchor['pred'][:,-1],counts=counts,
                     **{k:anchor[k] for k in ('key','hour','field','birth')})
        files[site] = dict(file=b.digest(path),models=models,pilot=len(y),events=int(y.sum()),queries=len(scores))
        print(site,len(y),len(scores),max(x['error'] for x in models.values()),flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/f'{site}.npz',entry['file'])
        b.require(entry['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=976,sites=files,names=NAMES,prior=PRIOR,lock=pin)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
