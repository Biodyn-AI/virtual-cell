"""Laboratory-specific ordinal mixture regression for the six hidden ranks."""
import numpy as np
from scipy.special import ndtr, ndtri, softmax

from scripts.repeat_percentile_projection import project

METHODS = ('ordinal_joint', 'ordinal_reference', 'ordinal_one', 'ordinal_diagonal',
           'ordinal_point', 'ordinal_continuous', 'ordinal_shuffled',
           'joint_reference_fit', 'joint_one_fit', 'joint_diagonal_fit', 'joint_point_fit',
           'joint_continuous_fit', 'joint_shuffled_fit', 'joint_ordinal')


def moments(y):
    """Mean and conditional variance of a normal score in each observed tie."""
    _,index,counts = np.unique(y,return_inverse=True,return_counts=True)
    probability = np.r_[0,counts.cumsum()]/len(y)
    cuts = ndtri(probability[1:-1])
    density = np.exp(-cuts**2/2)/np.sqrt(2*np.pi)
    # Both the density and z times the density vanish at either infinite end.
    mean = -np.diff(np.r_[0,density,0])*len(y)/counts
    second = 1-np.diff(np.r_[0,cuts*density,0])*len(y)/counts
    mid = (probability[1:]+probability[:-1])/2
    return mean[index],np.maximum(0,second-mean**2)[index],cuts,mid


def mapped(mean, variance, cuts, mid):
    """Integrate the empirical midrank step function for each component."""
    if len(cuts)==0:
        return np.full_like(mean,mid[0],dtype=float)
    prob = ndtr((mean[...,None]-cuts)/np.sqrt(variance)[...,None])
    return mid[0]+prob@np.diff(mid)


def update(x, person, y, uncertainty, p, diagonal=False):
    """Only X and component proportions use the unlabelled rows."""
    k = p.shape[1]
    mix = np.full((person.max()+1,k),2.)
    np.add.at(mix,person,p)
    mix /= mix.sum(1,keepdims=True)
    size = p.sum(0)+8
    center = (p.T@x)/size[:,None]
    design = np.c_[np.ones(len(y)),x[:len(y)]]
    cov,coef,noise = [],[],[]
    for j in range(k):
        moment = (x.T@(p[:,j,None]*x)+8*np.eye(5))/size[j]
        cov.append(moment-np.outer(center[j],center[j]))
        w = p[:len(y),j,None]
        gram = design.T@(w*design)+8*np.eye(6)
        b = np.linalg.solve(gram,design.T@(w*y))
        coef.append(b)
        error = y-design@b
        scatter = error.T@(w*error)+np.diag((w*uncertainty).sum(0)+8)
        if diagonal:
            scatter = np.diag(np.diag(scatter))
        noise.append(scatter/(w.sum()+8))
    return mix,center,np.array(cov),np.array(coef),np.array(noise)


def log_density(error,cov,uncertainty=None):
    """Expected log density up to a constant shared across components."""
    precision = np.linalg.solve(cov,np.eye(len(cov)))
    value = np.linalg.slogdet(cov)[1]+((error@precision)*error).sum(1)
    if uncertainty is not None:
        value += uncertainty@np.diag(precision)
    return -.5*value


def posterior(x, person, params, y=None, uncertainty=None):
    mix,center,cov,coef,noise = params
    logits = np.log(mix[person])
    for j in range(len(center)):
        logits[:,j] += log_density(x-center[j],cov[j])
        if y is not None:
            err = y-coef[j,0]-x[:len(y)]@coef[j,1:]
            logits[:len(y),j] += log_density(err,noise[j],uncertainty)
    return softmax(logits,axis=1)


def initial(x,k):
    unique,index = np.unique(x,axis=0,return_inverse=True)
    current = np.argmin(((unique-x.mean(0))**2).sum(1))
    nearest = np.full(len(unique),np.inf)
    group = np.zeros(len(unique),dtype=int)
    for j in range(k):
        distance = ((unique-unique[current])**2).sum(1)
        group[distance<nearest] = j
        nearest = np.minimum(nearest,distance)
        current = np.argmax(nearest)
    return np.eye(k)[group[index.reshape(-1)]]


def fit(x, person, y, uncertainty, *, steps=32, components=8, supervised=False, diagonal=False):
    if (x.shape!=(len(person),5) or y.shape!=uncertainty.shape or y.shape[1]!=6
            or len(y)>len(x) or np.any(uncertainty<0) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.isfinite(uncertainty).all()):
        raise ValueError('Require five observed channels and six reference scores')
    if supervised:
        x,person = x[:len(y)],person[:len(y)]
    params = update(x,person,y,uncertainty,initial(x,components),diagonal)
    for _ in range(steps):
        p = posterior(x,person,params,y,uncertainty)
        params = update(x,person,y,uncertainty,p,diagonal)
    return params


def transform(measured):
    scores = np.empty_like(measured,dtype=float)
    variances = np.empty_like(scores)
    maps = []
    for i,person in enumerate(measured):
        row = []
        for j,y in enumerate(person.T):
            scores[i,:,j],variances[i,:,j],cuts,mid = moments(y)
            row.append((cuts,mid))
        maps.append(row)
    return scores.reshape(-1,6),variances.reshape(-1,6),maps


def expectations(queries, maps, params, continuous):
    _,_,_,coef,noise = params
    var = np.diagonal(noise,axis1=1,axis2=2)
    forecasts = []
    for i,x in enumerate(queries):
        mix = posterior(x,np.full(len(x),i),params)
        mu = np.einsum('np,kpd->nkd',np.c_[np.ones(len(x)),x],coef)
        if continuous:
            rank = ndtr(mu/np.sqrt(1+var))
        else:
            rank = np.empty_like(mu)
            for j,(cuts,mid) in enumerate(maps[i]):
                rank[:,:,j] = mapped(mu[:,:,j],var[:,j],cuts,mid)
        values = (mix[:,:,None]*rank).sum(1)
        forecasts.append(project(values-values.mean(0)+.5))
    return forecasts


def predict_direct(panels, measured, *, steps=32):
    if (measured.shape!=(len(panels),128,6) or any(p.shape[1]!=5 or len(p)<=128 for p in panels)
            or np.any(measured<0) or not np.isfinite(measured).all()):
        raise ValueError('Require 128 paired examples and visible queries')
    visible = [np.log1p(np.asarray(p,dtype=float)) for p in panels]
    z = [(v-v.mean(0))/np.maximum(v.std(0),.15) for v in visible]
    queries = [v[128:] for v in z]
    x = np.vstack([v[:128] for v in z]+queries)
    ids = np.arange(len(z))
    person = np.r_[np.repeat(ids,128),np.repeat(ids,list(map(len,queries)))]
    scores,variances,maps = transform(measured)
    rng = np.random.default_rng(418)
    shuffled = np.stack([rng.permutation(y) for y in measured])
    forecasts,info = {},{}
    settings = [(0,{}),(1,{'supervised':True}),(2,{'components':1}),(3,{'diagonal':True}),
                (4,{}),(6,{})]
    for j,options in settings:
        y,v = (scores,variances) if j!=6 else transform(shuffled)[:2]
        if j==4:
            v = np.zeros_like(v)
        params = fit(x,person,y,v,steps=steps,**options)
        mix,_,cov,_,noise = params
        info[METHODS[j]] = dict(mass=mix.mean(0).tolist(),
                                min_observed=float(np.linalg.eigvalsh(cov).min()),
                                min_conditional=float(np.linalg.eigvalsh(noise).min()))
        forecasts[METHODS[j]] = expectations(queries,maps,params,False)
        if j==0:
            forecasts[METHODS[5]] = expectations(queries,maps,params,True)
    return {k:forecasts[k] for k in METHODS[:7]},info


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(101,101) or not np.isfinite(g).all():
        raise ValueError('Require 100 columns and one target')
    penalty = np.full(100,.0001)
    penalty[np.r_[:54,68:81,91:100]] = .00001
    weights = {}
    for key,extra in zip(METHODS[7:],[94,95,96,97,98,99,93],strict=True):
        ids = np.r_[:93,extra]
        w = np.zeros(100)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        weights[key] = w
    return weights
