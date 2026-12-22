"""992. Calibrate survival curves of growth using cross-fitted predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scripts import systems_growth_consensus as original
from scripts import systems_growth_consensus_linked as linked
from scripts import systems_growth_geometry as grid
from scripts import systems_growth_thinning_score as prior
from scripts.systems_growth_transport import unique

base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-calibration'
PLAN = '6b667d24782f99122be423ba447eaaf3fb48dd5118ef3b7cfd1109c67bccfb02'
PARENT = '116f4079380fb2ec5c6385202f920bc3e33f23a272aa440379ff1d155c76988d'
NAMES = ['cdf992','constant992','no_singles992','no_support992','no_spread992',
         'linked_only992','midpoint992','peers992','linear992','calibration992']
MODES = ['full','constant','no_singles','no_support','no_spread','linked_only','linear']


def features(p,middle,n):
    low,high = middle.min(1),middle.max(1)
    return np.column_stack([np.ones(len(n)),(100.-low)/50.,(high-100.)/15.,n/60.,
        abs(p[:,0]-p[:,1])/10.,np.ptp(p[:,4:7],axis=1)/10.]).clip(0,1)


def objective(p,z,y,w,linear):
    offsets = np.array([-20.,-10.,-4.,0.,4.,10.,20.])
    t = np.median(p,axis=1)[:,None]+offsets
    votes = (p[:,None,:]-t[:,:,None])/10.
    if not linear:
        votes = np.arcsinh(votes)
    design = np.concatenate([np.ones((*votes.shape[:2],1)),votes],axis=2)
    responses = y[:,None]>t
    mass = w[:,None]/len(offsets)
    def value(theta):
        coefficients = z@theta.reshape(z.shape[1],-1)
        logits = np.einsum('ijk,ik->ij',design,coefficients)-.01*offsets
        loss = np.sum(mass*(np.logaddexp(logits,0.)-responses*logits))
        derivative = mass*(expit(logits)-responses)
        gradient = z.T@np.einsum('ijk,ij->ik',design,derivative)
        return loss+.001*(theta@theta),gradient.ravel()+.002*theta
    return value


def fit(p,z,y,w,linear):
    fun = objective(p,z,y,w,linear)
    shape = (z.shape[1],p.shape[1]+1)
    bounds = [(None,None)]+[(0.,None)]*p.shape[1]
    answer = minimize(fun,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',
        bounds=bounds*z.shape[1],options=dict(ftol=1.e-13,gtol=1.e-8,maxiter=300))
    beta = answer.x.reshape(shape)
    loss,g = fun(answer.x)
    grad = g.reshape(shape)
    fixed = beta[:,1:]==0.
    grad[:,1:][fixed] = np.minimum(0.,grad[:,1:][fixed])
    stationary = float(abs(grad).max())
    assert stationary<1.e-5 and (beta[:,1:]>=0).all()
    return beta,dict(iterations=answer.nit,objective=float(loss),stationarity=stationary)


def median(p,z,beta,linear):
    assert (beta[:,1:]>=0.).all() and (z>=0.).all()
    center = np.median(p,axis=1)
    coeff = z@beta
    def odds(t):
        votes = (p-t[:,None])/10.
        if not linear:
            votes = np.arcsinh(votes)
        return .01*(center-t)+coeff[:,0]+np.sum(votes*coeff[:,1:],axis=1)
    # The fixed minimum slope bounds distance to the zero without assuming
    # a finite measurement range for reported percentage growth.
    radius = 1.+100.*abs(odds(center))
    lo,hi = center-radius,center+radius
    assert (odds(lo)>0).all() and (odds(hi)<0).all()
    for _ in range(55):
        t = .5*(lo+hi)
        above = odds(t)>0.
        lo,hi = np.where(above,t,lo),np.where(above,hi,t)
    assert abs(odds(t)).max()<1.e-9
    return t


def project(t,a,b):
    return np.clip(t,np.minimum(a,b),np.maximum(a,b))


def check_folds(rows,folds):
    plate = rows.groupby(['site','experiment','plate']).ngroup().to_numpy()
    visits = np.zeros(len(rows),int)
    for training,validation in folds:
        assert set(rows.pair.iloc[training]).isdisjoint(rows.pair.iloc[validation])
        assert set(plate[training]).isdisjoint(plate[validation])
        np.add.at(visits,validation,1)
    assert (visits==1).all()


def collect(site,phase,sources):
    rows,_,y,x,offset,w = grid.source.data(site,phase)
    name = site+'_'+phase+'.npz'
    root,members = sources[891]
    ids = rows.center.to_numpy()[len(y):]
    assert base.digest(root/name)==members[name]
    with np.load(root/name) as model,np.load(prior.src.OUT/'issued'/name) as history:
        np.testing.assert_array_equal(model['ids'],ids)
        np.testing.assert_array_equal(model['support'],rows.center.iloc[:len(y)])
        np.testing.assert_array_equal(history['ids'],ids)
        committee = np.column_stack([x[:,84:86],model['full'][:,0],model['pair'][:,0]])
        n = history['donors']
    roster = base.roster(site,phase)
    np.testing.assert_array_equal(ids,roster.center)
    target = None
    if phase=='development':
        read = base.release('nci_replicates_historical',base.FEATURE,'2026-12-17-nci-replicates/')
        with np.load(read(site+'_development.npz')) as archive:
            target = archive['y']
            np.testing.assert_allclose(x[:,84]+10.*offset,target,atol=1.e-10,rtol=0.)
    return roster,committee,n,x[:,86:88],target,w


def trains(frame,model):
    # The complete forecast chain, including training packets, was checked by prior.load.
    with np.load(model.OUT/'issued/training.npz') as f:
        np.testing.assert_array_equal(f['ids'],frame.center)
        split = [(f['train'+str(j)],f['validation'+str(j)]) for j in range(4)]
        check_folds(frame,split)
        np.testing.assert_array_equal(f['receiving'].mean(0),f['pred'][len(frame):])
        return f['pred']


def issue():
    assert __debug__ and base.digest(Path('docs/systems_growth_calibration_plan.md'))==PLAN
    banks = prior.load(PARENT)
    sources = original.archives()
    blocks = [collect(s,k,sources) for k in ('development','held') for s in ('FF','FG')]
    frames,votes,counts,singles,outcomes,weights = zip(*blocks)
    for a,b in zip(frames[:2],frames[2:],strict=True):
        base.separate(a,b)
    frame = pd.concat(frames[:2],ignore_index=True)
    y,w = np.concatenate(outcomes[:2]),np.concatenate(weights[:2])
    np.testing.assert_allclose(w,original.balance(frame))
    m = len(y)
    p = np.column_stack([np.vstack(votes),trains(frame,linked),trains(frame,original)])
    assert p.shape==(62017,10) and m==46870 and np.isfinite(p).all()
    z = features(p,np.vstack(singles),np.concatenate(counts))
    out = OUT/'issued'
    out.mkdir()
    fit_log,files,roots,coefficients = {},{},[],{}
    for mode in MODES:
        drop = dict(constant=[1,2,3,4,5],no_singles=[1,2],no_support=[3],no_spread=[4,5])
        context = np.delete(z,drop.get(mode,[]),axis=1)
        panel = p[:,:7] if mode=='linked_only' else p
        beta,fit_log[mode] = fit(panel[:m],context[:m],y,w,mode=='linear')
        coefficients[mode] = beta
        roots.append(median(panel[m:],context[m:],beta,mode=='linear'))
        print(mode,fit_log[mode],flush=True)
    np.savez(out/'training.npz',p=p,z=z,ids=frame.center.to_numpy(),**coefficients)
    files['training.npz'] = base.digest(out/'training.npz')
    split = np.split(np.column_stack(roots),[len(frames[2])])
    for j,site in enumerate(('FF','FG')):
        rows,labels,pred = banks[site]
        np.testing.assert_array_equal(rows.center,frames[j+2].center)
        def get(name):
            return pred[:,labels.index(name)]
        left = get('low979')
        right = .5*(get('linear979')+get('uncorrected979'))
        peers = left+.75*(get('recovery')-get('disconnected_blend'))
        direct = split[j]
        constrained = project(direct,left[:,None],right[:,None])
        values = np.column_stack([direct[:,0],constrained[:,1:6],.5*(left+right),
                         project(direct[:,0],peers,right),constrained[:,6],constrained[:,0]])
        unique(np.column_stack([pred,values]))
        assert values.shape==(len(rows),10) and np.isfinite(values).all()
        file = site+'.npz'
        np.savez(out/file,ids=rows.center.to_numpy(),names=NAMES,values=values,
                 roots=direct,donors=counts[j+2])
        files[file] = base.digest(out/file)
    record = dict(study=992,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,fit=fit_log,numpy=np.__version__)
    path = out/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()
