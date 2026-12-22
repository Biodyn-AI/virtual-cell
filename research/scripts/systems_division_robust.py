"""1017. Smooth worst-recording loss changes from spatial and timing evidence."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, logsumexp, softmax
from scripts import systems_division_countdown as parent
from scripts import systems_division_renewal as b
from scripts.systems_division_pilot import previous
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-robust'
PLAN = '9fd727591188dd6cb14fa9229c99f35eb6a7b4aa6e2c299e846a6e0dd1106eb1'
PRIOR = '0ef94ab055330214d32e7154022aa8fc225392c0d8803d4b580dcd68fd399d90'
SCORES = '5da18ef4e5b96d538e504d7c03d7514eed0e32827b889b34bc18f599dcea2a6b'
FITS = ('average','site','recording','cool','warm','no_exchange','no_time','collapsed','joint')
MODES = (*FITS[:-1],'rotate','half','joint')
NAMES = tuple('robust_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_robust_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def groups(field,hour,mode):
    if mode=='site':
        return [np.arange(len(field))]
    code = np.unique(field,return_inverse=True)[1]
    if mode!='recording':
        code = 2*code+(hour>=36)
    order = np.argsort(code,kind='stable')
    return np.split(order,np.flatnonzero(np.diff(code[order]))+1)


def summarize(matrix,residual,field,hour,mode):
    stats = []
    for ix in groups(field,hour,mode):
        x = matrix[ix]
        stats.append((x.T@x/len(ix),x.T@residual[ix]/len(ix)))
    return tuple(np.stack(a) for a in zip(*stats))


def objective(beta,stats,mode):
    # Every recording contributes a convex quadratic regret relative to phase.
    t = {'cool':.25,'warm':4.}.get(mode,1.)
    value,gradient = .05*(beta@beta),.1*beta
    for gram,target in stats:
        projected = gram@beta
        score = 1000*((projected-2*target)@beta)
        if mode=='average':
            weight = np.full(len(score),1./len(score))
            risk = score.mean()
        else:
            weight = softmax(score/t)
            risk = t*(logsumexp(score/t)-np.log(len(score)))
        value += risk/len(stats)
        gradient += 2000/len(stats)*(weight@(projected-target))
    return value,gradient


def fit(stats,mode):
    start = np.zeros(stats[0][1].shape[1])
    opt = minimize(objective,start,args=(stats,mode),jac=True,method='BFGS',
                   options={'gtol':1.e-10,'maxiter':500})
    err = float(np.linalg.norm(opt.jac))
    assert np.isfinite(opt.fun) and opt.fun<=1.e-12 and err<1.e-6, (mode,opt.message,err)
    return opt.x,err


def design(x,p,forward,exchange,prob,mode):
    r = (p-.1)/(p+.1)
    static = np.c_[np.ones(len(r)),r,r**2,(forward[:,3]-forward[:,7])/(.1+p),
                   x[:,2],np.clip(x[:,1]/12,0,2),x[:,13:15]]
    extra = []
    if mode!='no_exchange':
        z = np.clip(exchange*10,-3,3)
        extra.extend((z,abs(z)))
    if mode!='no_time':
        split = prob[:,2:]
        def odds(v):
            return logit(np.clip(v,1.e-5,.99999))/3
        if mode=='collapsed':
            extra.append(odds(np.c_[split.sum(1),prob[:,1]]))
        else:
            extra.append(odds(np.c_[split,prob[:,1]]))
            for j in (1,2):
                extra.append(np.log((split[:,:j].sum(1)+1.e-5)/(split[:,j:].sum(1)+1.e-5))/3)
    z = np.column_stack(extra)
    return (p*(1-p))[:,None]*np.column_stack((static,z,z*r[:,None]))


def inputs(site,receipts):
    old,spatial,_ = receipts
    name = site+'.npz'
    packets = [b.load(b.checked(model.HOME/name,note['sites'][site]['file']))
               for model,note in zip((parent,parent.parent,parent.parent.parent),receipts)]
    x,f,lag,forward,keys = b.inputs(site)
    keep = x[:,0]>=24
    lag = lag[keep[:len(lag)]]
    x,f,forward = x[keep].astype(float),f[keep],forward[keep].astype(float)
    n = len(lag)
    assert x[:n,0].max()==46 and x[n:,0].min()==48
    assert old['sites'][site]['pilot']==spatial['sites'][site]['pilot']==n
    ids = dict(field=f[n:],hour=x[n:,0],birth=x[n:,2],key=keys)
    for packet,model in zip(packets,(parent,parent.parent,parent.parent.parent)):
        np.testing.assert_equal(packet['names'],model.NAMES)
        for k,r in ids.items():
            np.testing.assert_equal(packet[k],r)
    p = b.load(previous(name))['phase'].astype(float)
    timing,boundary,anchor = packets
    exchange = boundary['signals'][:,:,0].copy()
    prob = timing['prob'][-1].copy()
    np.testing.assert_allclose(prob.sum(1),1.,atol=1.e-12)
    assert exchange.shape==(len(f),4) and prob.shape==(len(f),6) and p.shape==(len(f),)
    return (x,p,forward,exchange,prob),(lag>0)-p[:n],f,anchor['pred'][:,-1],ids


def issue(pin):
    old = freeze(pin)
    spatial = parent.freeze(old['lock'])
    transfer = json.loads(b.checked(parent.parent.parent.HOME/'issued.json',spatial['prior']).read_text())
    panels = [inputs(site,(old,spatial,transfer)) for site in b.SITES]
    shifts = [{} for _ in panels]
    fits,gaps = {},{}
    for mode in FITS:
        matrix = [design(*v,mode) for v,*_ in panels]
        stats = [summarize(g[:len(y)],y,f[:len(y)],v[0][:len(y),0],mode)
                 for g,(v,y,f,_,_) in zip(matrix,panels)]
        beta,err = fit(stats,mode)
        fits['coef_'+mode],gaps[mode] = beta,err
        for i,(g,(_,y,*_)) in enumerate(zip(matrix,panels)):
            shifts[i][mode] = g[len(y):]@beta
        print(mode,err,flush=True)
    files = {}
    for site,(_,y,_,a,ids),delta in zip(b.SITES,panels,shifts):
        rotated = np.empty_like(a)
        for ix in images(ids['field'],ids['hour']):
            rotated[ix] = np.roll(delta['joint'][ix],1)
        delta.update(rotate=rotated,half=.5*delta['joint'])
        pred = np.clip(a[:,None]+np.column_stack([delta[k] for k in MODES]),0.,1.)
        assert pred.shape==(b.SITES[site][0],len(NAMES)) and np.isfinite(pred).all()
        stamp = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids,**fits)
        files[site] = dict(file=stamp,queries=len(a),pilot=len(y))
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1017,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,gradient=gaps)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
