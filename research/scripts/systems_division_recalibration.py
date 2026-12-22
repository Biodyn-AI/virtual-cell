"""938. Recalibrate ordered probabilities with a forward model of follow-up."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from scipy.optimize import isotonic_regression,lsq_linear
from scipy.special import expit
from scripts import systems_division_context as parent
from scripts import systems_division_renewal as b
from scripts import repeat_live_observation as observe

HOME = b.BASE/'2026-12-19-systems-division-recalibration'
PLAN = '6822f9c9854b69021a906a1568add4b1be307f60f4fe9f6da056396b67ba5334'
PRIOR = '12d9fa8ed0dad49a7d63312801daeb3f72d64e687e38866619e0e0d5c7407713'
BOUNDARY = '39d327cd4ac71871e866e8a7ad40a98634b5c65c5a94d302b49419884e7c7287'
NAMES = ('recal_base','recal_gate','recal_half','recal_single','recal_unsupervised',
         'recal_raw','recal_rotate','recal_local','recal_order','recal_levels','recal_distribution')
BASES = ('stage_no_lineage','vector_raw','ctx_lag','ctx_fixed','blend_boost')
require = b.require


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_recalibration_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


def trees(x,f,lag,rounds=160):
    """Fit on resolved split status and all interruption statuses, separately."""
    h = x[:,0]
    require(h[:len(lag)].max()==46 and h[len(lag):].min()==48 and not np.any(h%2),
            'Wrong pilot boundary')
    features = observe.features(x,f)
    edge = observe.boundary(features)
    states = {}
    raw = np.full((len(x),2),np.nan)
    for cut,stop in [(24,36),(36,48),(48,72)]:
        fit = h[:len(lag)]+2<=cut
        assess = (h>=cut)&(h<stop)
        require(fit.any() and assess.any() and np.all(h[:len(lag)][fit]+2<=cut),
                'Cutoff violation')
        for j,(name,visible,y,mask) in enumerate([('q',features,lag>0,fit&(lag>=0)),
                                                 ('g',edge,lag<0,fit)]):
            prob,model = observe.learner(visible[:len(lag)][mask],y[mask],f[:len(lag)][mask],
                                         visible[assess],rounds)
            raw[assess,j] = prob
            states.update({f'{cut}_{name}_{k}':v for k,v in model.items()})
            states[f'{cut}_{name}_rows'] = np.flatnonzero(mask)
    require(np.isfinite(raw[h>=24]).all(),'Missing forecasts')
    return raw[h>=24],states


def evidence(p,y,w):
    high = p>=.1
    risk = p[high].clip(1.e-12,1-1.e-12)
    logs = np.where(y[high],np.log(.25),np.log1p(-risk/4)-np.log1p(-risk))
    ratio = float(w[high]@logs)
    return float(.01+.98*expit(2*(ratio-np.log(8)))),ratio


def tie_mean(ordered,values):
    if len(ordered)<2 or np.all(ordered[1:]!=ordered[:-1]):
        return values
    start = np.r_[True,ordered[1:]!=ordered[:-1]]
    index = np.cumsum(start)-1
    return (np.bincount(index,weights=values)/np.bincount(index))[index]


def assign(score,levels):
    order = np.argsort(-score,kind='stable')
    result = np.empty_like(levels)
    result[order] = tie_mean(score[order],levels)
    return result


def basis(n):
    h = np.maximum(1.-10.*(np.arange(n)+.5)/n,0.)
    return np.column_stack((1-h,h))


def coefficients(p,q,groups,wt,y,gate,single):
    design = np.empty((len(p),1 if single else 2))
    target = np.empty(len(p))
    for ix in groups:
        a = (1-gate)*p[ix]+gate*q[ix]
        order = np.argsort(-a,kind='stable')
        high = np.sort(p[ix])[::-1]
        gap = np.sort(q[ix])[::-1]-high
        design[ix] = gap[:,None] if single else gap[:,None]*basis(len(ix))
        target[ix] = tie_mean(a[order],y[ix][order])-high
    penalty = np.sqrt(4/(gate*(1-gate)))
    size = design.shape[1]
    x = np.vstack((np.sqrt(wt[:,None])*design,penalty*np.eye(size)))
    response = np.r_[np.sqrt(wt)*target,np.full(size,penalty*gate)]
    fit = lsq_linear(x,response,bounds=(0,1),tol=1.e-12,method='bvls')
    require(fit.success and fit.optimality<1.e-8,'Nonstationary calibration')
    return np.broadcast_to(fit.x,2).tolist()


def profile(p,q,beta):
    first,second = np.sort(p)[::-1],np.sort(q)[::-1]
    levels = first+(basis(len(p))@beta)*(second-first)
    if np.any(levels[:-1]<levels[1:]):
        levels = isotonic_regression(levels,increasing=False).x
    return levels


def forecast(p,raw,f,h,y,base):
    n = len(y)
    require(h[:n].min()==24 and h[:n].max()==46 and h[n:].min()==48 and h[n:].max()<=70,
            'Invalid calibration clock')
    groups = observe.images(f[:n],h[:n])
    images = observe.images(f[n:],h[n:])
    wt = observe.weights(f[:n])
    gate,log_ratio = evidence(p[:n],y,wt)
    m = int(sum(y))
    fraction = m**2/(m**2+256**2)
    a = (1-fraction)*base[:,:2].mean(1)+fraction*base[:,2:4].mean(1)
    q,g = raw.T
    rotated = np.r_[observe.rotate(g[:n],f[:n],h[:n]),observe.rotate(g[n:],f[n:],h[n:])]
    bnd = q*(1-g)
    choices = dict(full=bnd,half=bnd,single=bnd,raw=q,rotate=q*(1-rotated))
    fitted = {}
    out = {}
    for mode,second in choices.items():
        w = .5 if mode=='half' else gate
        beta = coefficients(p[:n],second[:n],groups,wt,y,w,mode=='single')
        fitted[mode] = beta
        b1 = .5*(second[n:]+base[:,4])
        ordering = (1-w)*a+w*b1
        values = np.empty(len(a))
        if mode=='full':
            out.update(base=a,gate=ordering)
            for name in ('unsupervised','local','order','levels'):
                out[name] = np.empty(len(a))
        for ix in images:
            levels = profile(a[ix],b1[ix],beta)
            values[ix] = assign(ordering[ix],levels)
            if mode=='full':
                original = p[n:][ix]
                alternative = second[n:][ix]
                out['unsupervised'][ix] = assign(ordering[ix],profile(a[ix],b1[ix],[w,w]))
                out['local'][ix] = assign((1-w)*original+w*alternative,profile(original,alternative,beta))
                out['order'][ix] = assign(ordering[ix],np.sort(a[ix])[::-1])
                out['levels'][ix] = assign(a[ix],levels)
        out['distribution' if mode=='full' else mode] = values
    matrix = np.column_stack([out[key.removeprefix('recal_')] for key in NAMES])
    require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Risk support')
    warn = p[:n]>=.1
    return matrix,dict(gate=gate,log_ratio=log_ratio,fraction=fraction,parameters=fitted,
                       pilot=n,events=m,alerts=int(warn.sum()),found=int(y[warn].sum()),
                       expected=float(p[:n][warn].sum()),queries=len(a))


def issue(pin):
    freeze(pin)
    files = {}
    for site in b.SITES:
        x,f,lag,_,key = b.inputs(site)
        z = parent.parent.context(site)
        same = np.testing.assert_array_equal
        pilot = z['calibration']>=2
        n = len(pilot)
        same(z['x'],x[x[:,0]>=24])
        same(z['field'],f[x[:,0]>=24])
        same(pilot,lag[x[:len(lag),0]>=24]>0)
        earlier = b.load(previous(site+'.npz'))
        root = b.BASE/'2026-12-17-live-observation'
        source = 'history_'+site+'.npz'
        with np.load(b.checked(root/source,b.manifest(root/'SHA256SUMS',BOUNDARY)[source])) as ref:
            for k,value in [('field',f[len(lag):]),('hour',x[len(lag):,0]),('key',key)]:
                same(ref[k],value)
                same(earlier[k],value)
            names = ref['names'].tolist()
            reference = ref['prob'][:,[names.index(k) for k in ('observed_open','observed_boundary')]]
        same(earlier['names'],parent.NAMES)
        same(earlier['phase'],z['p'][n:])
        a = earlier['base']
        aux = earlier['pred'][:,[parent.NAMES.index(k) for k in BASES[2:4]]]
        base = np.column_stack([a[:,:2],aux,a[:,2]])
        raw,states = trees(x,f,lag)
        pair = np.column_stack([raw[n:,0],raw[n:,0]*(1-raw[n:,1])])
        np.testing.assert_allclose(pair,reference,atol=2.e-12,rtol=0.)
        scores,note = forecast(z['p'],raw,z['field'],z['hour'],pilot,base)
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,key=key,field=f[len(lag):],hour=x[len(lag):,0],birth=x[len(lag):,2],
                     pred=scores,names=NAMES,base=base,phase=z['p'],raw=raw)
        trees_path = HOME/(site+'_trees.npz')
        with trees_path.open('xb') as stream:
            np.savez(stream,**states)
        note.update(file=b.digest(path),trees=b.digest(trees_path),
                    max_390_difference=float(abs(pair-reference).max()))
        files[site] = note
        print(site,note,flush=True)
        del x,z,earlier,raw,states
    freeze(pin)
    for site,note in files.items():
        b.checked(HOME/(site+'.npz'),note['file'])
        b.checked(HOME/(site+'_trees.npz'),note['trees'])
        require(note['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=938,lock=pin,prior=PRIOR,names=NAMES,sites=files,
                   peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('Issued',parent.parent.save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
