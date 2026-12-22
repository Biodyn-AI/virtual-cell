"""986. Conditional comparisons of cells from the same image, with fixed expected counts."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from scripts import systems_division_renewal as b
from scripts import systems_division_trust as parent
from scripts.repeat_live_observation import images
from scripts.systems_division_recalibration import assign
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-duel'
PRIOR = 'e81e38c0e06ae1c709b7a3b01d8d706194faf4d58083707013d2950c4392f93c'
PLAN = 'af99db980bd1a1a3053b9d6d08faec59eeed424b5f80d7e9812ecd2ff7d36e9c'
FITS = ('joint','uniform','nonrecurrent','no_history','rows')
MODES = ('local','common','uniform','nonrecurrent','no_history','rows','rotate',
         'full','free','phase','order','levels','joint')
NAMES = tuple('duel_'+k for k in MODES)


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_duel_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    return parent.freeze(b.digest(previous('frozen.sha256')))


def odds(p):
    return logit(np.clip(p,.00001,.99999))


def features(p,raw,seq,x,n):
    r = seq[:,2:].sum(1)
    q = raw[:,0]*(1.-raw[:,1])
    cues = np.column_stack((odds(p),odds(q),odds(raw[:,1]),odds(r),odds(seq[:,1]),
                            seq[:,2:4].sum(1)/r,np.log1p(x[:,1]),x[:,[2,6,13,14,17,18,23,24,25]]))
    cues = np.column_stack((cues,cues*(p/(p+.05))[:,None]))
    b.require(cues.shape==(len(p),32) and 0<n<len(p) and np.isfinite(cues).all(),'Invalid predictors')
    return np.clip((cues-cues[:n].mean(0))/np.maximum(.1,cues[:n].std(0)),-4.,4.)


def weights(f):
    _,idx,size = np.unique(f,return_inverse=True,return_counts=True)
    return (len(f)/len(size))/size[idx]


def pairs(p,f,h,y,weighted):
    """One positive and one non-event in the same frame. No between-image negatives."""
    v = .1+p/(p+.05) if weighted else np.ones_like(p)
    left,right,wt = [],[],[]
    w = weights(f)
    for ix in images(f,h):
        pos,neg = ix[y[ix]],ix[~y[ix]]
        if not (len(pos) and len(neg)):
            continue
        i,j = np.repeat(pos,len(neg)),np.tile(neg,len(pos))
        left.append(i)
        right.append(j)
        wt.append(w[i]*v[i]*v[j]/v[ix].sum())
    b.require(bool(left),'No discordant pairs')
    weight = np.concatenate(wt)
    return np.concatenate(left),np.concatenate(right),weight*(y.sum()/weight.sum())


def design(x,p,f,h,y,mode):
    if mode=='rows':
        sign = np.where(y,1.,-1.)
        return sign[:,None]*x,sign*odds(p),weights(f)
    i,j,w = pairs(p,f,h,y,mode!='uniform')
    delta = x[i]-x[j]
    if mode=='nonrecurrent':
        delta[:,np.r_[3:6,19:22]] = 0.
    if mode=='no_history':
        delta[:,np.r_[6:16,22:32]] = 0.
    return delta,odds(p[i])-odds(p[j]),w


def objective(beta,train,center):
    x,offset,w = train
    neg = -(offset+x@beta)
    scale = beta-center
    return w@np.logaddexp(0.,neg)+32*(scale@scale),64*scale-x.T@(w*expit(neg))


def fit(train,center):
    opt = minimize(objective,center,args=(train,center),jac=True,method='L-BFGS-B',
                   options=dict(ftol=1.e-14,gtol=1.e-9,maxiter=300))
    # A final Newton step makes the score-equation check independent of the stopping rule.
    x,offset,w = train
    r = expit(offset+x@opt.x)
    hessian = 64*np.eye(x.shape[1])+x.T@(x*(w*r*(1-r))[:,None])
    beta = opt.x-np.linalg.solve(hessian,opt.jac)
    b.require(np.max(np.abs(objective(beta,train,center)[1]))<1.e-6,'Fit failed stationarity')
    return beta


def balance(a,d,f,h):
    """The scalar offset for each image lies between minus the largest and smallest shift."""
    b.require(np.all((a>0)&(a<1)),'Need interior anchors')
    _,idx = np.unique(np.column_stack((f,h)),axis=0,return_inverse=True)
    total = np.bincount(idx,weights=a)
    logits = logit(a)+d
    lo,hi = np.full_like(total,-d.max()),np.full_like(total,-d.min())
    for _ in range(50):
        mid = (lo+hi)/2
        small = np.bincount(idx,weights=expit(logits+mid[idx]))<total
        lo,hi = np.where(small,mid,lo),np.where(small,hi,mid)
    out = expit(logits+mid[idx])
    np.testing.assert_allclose(np.bincount(idx,weights=out),total,atol=2.e-11,rtol=0.)
    return out


def forecast(panel,coeff):
    n = len(panel['y'])
    x,p,f,h = [panel[k][n:] for k in ('x','p','f','h')]
    a = panel['a']
    out = {}
    for key,beta in coeff.items():
        d = np.clip(x@beta,-2,2)/2
        out[key] = balance(a,d,f,h)
    d = np.clip(x@coeff['joint'],-2,2)/2
    shifted = np.empty_like(d)
    out['levels'],out['order'] = np.empty_like(a),np.empty_like(a)
    for ix in images(f,h):
        shifted[ix] = np.roll(d[ix],1)
        new = out['joint'][ix]
        out['order'][ix] = assign(new,np.sort(a[ix])[::-1])
        out['levels'][ix] = assign(a[ix],np.sort(new)[::-1])
    out.update(rotate=balance(a,shifted,f,h),full=balance(a,2*d,f,h),
               free=expit(logit(a)+d),phase=balance(p,d,f,h))
    return np.column_stack([out[key] for key in MODES])


def learn(panels):
    coeff = [{} for _ in panels]
    centers = {}
    counts = [int(s['y'].sum()) for s in panels]
    zero = np.zeros(32)
    for mode in FITS:
        blocks = []
        for s in panels:
            n = len(s['y'])
            b.require(s['h'][:n].max()<=46,'Future pilot')
            b.require(s['h'][n:].min()==48 and len(s['a'])==len(s['f'])-n,'Invalid clock')
            blocks.append(design(*(s[k][:n] for k in ('x','p','f','h')),s['y'],mode))
        common = tuple(np.concatenate(z) for z in zip(*[
            (x,o,w*np.sqrt(64/m)) for (x,o,w),m in zip(blocks,counts,strict=True)]))
        center = fit(common,zero)
        centers[mode] = center.tolist()
        del common
        for model,block in zip(coeff,blocks,strict=True):
            model[mode] = fit(block,center)
            if mode=='joint':
                model['common'] = center
                model['local'] = fit(block,zero)
        if mode=='joint':
            npairs = [len(t[1]) for t in blocks]
        print('Fit',mode,flush=True)
    bank = [forecast(s,model) for s,model in zip(panels,coeff,strict=True)]
    return bank,dict(shared=centers,local=[{k:v.tolist() for k,v in c.items()} for c in coeff],pairs=npairs)


def inputs(site,receipt):
    x,fields,lag,_,key = b.inputs(site)
    p,raw,f,h,y,anchor = parent.parent.parent.inputs(site)
    keep = x[:,0]>=24
    np.testing.assert_equal(fields[keep],f)
    np.testing.assert_equal(x[keep,0],h)
    np.testing.assert_equal(lag[keep[:len(lag)]]>0,y)
    name = site+'.npz'
    net = b.load(b.checked(parent.parent.network.HOME/name,receipt['files'][name]))
    for k,j in [('field',f),('hour',h)]:
        np.testing.assert_equal(net[k],j)
    np.testing.assert_equal(net['key'][len(y):],key)
    np.testing.assert_equal(net['average'],net['prob'].mean(1,dtype=float))
    cues = features(p,raw,net['average'][0],x[keep],len(y))
    return dict(p=p,x=cues,f=f,h=h,y=y,a=anchor['pred'][:,-1],key=key,birth=anchor['birth'])


def issue(pin):
    receipt = freeze(pin)
    panels = [inputs(site,receipt) for site in b.SITES]
    bank,info = learn(panels)
    files = {}
    for site,s,pred in zip(b.SITES,panels,bank,strict=True):
        n = len(s['y'])
        b.require(pred.shape==(b.SITES[site][0],len(NAMES)) and ((pred>=0)&(pred<=1)).all(),'Forecast shape or bounds')
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=pred,names=NAMES,field=s['f'][n:],hour=s['h'][n:],
                     key=s['key'],birth=s['birth'],base=s['a'])
        files[site] = dict(file=b.digest(path),pilot=n,events=int(s['y'].sum()),queries=len(pred))
        print(site,files[site],flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=986,lock=pin,names=NAMES,sites=files,fits=info,prior=PRIOR)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
