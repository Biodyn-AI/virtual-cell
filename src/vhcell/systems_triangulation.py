"""Learn RNA transfer error from native-clock, whole-program exclusions."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from . import systems_cascade as cascade
from .systems_mixture import predict as kinetic
from .systems_noise import assay_noise, interpolate
from .systems_observer import sensor_prediction

K = 'GSE69822'
M = 'E-MTAB-9881'
LAB = {K:'Kiselev', M:'Manchester', 'GSE33538':'Weizmann', 'GSE53405':'Weizmann'}
ARMS = ('offset','residual','direct','shuffled','smooth','anchored','no_anchor',
        'linear_corrected','linear_direct','transfer')
GRID = [(0.,0.)]+[(s,f) for s in (.08,.25,.75,2.) for f in (0.,.55,.95)]


@dataclass
class Source:
    times: np.ndarray
    y: np.ndarray
    covariance: np.ndarray
    gain: np.ndarray


def center(y,fit):
    median = [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in y[fit].T]
    return y-np.array(median)


def programs(keys):
    return [sorted(k for k in keys if LAB[k]==group) for group in sorted({LAB[k] for k in keys})]


def prepare(training,gains,technical,fit):
    """Learn the shared 604 variance on fit genes and extend it to each technical block."""
    sources = {}
    for key,(_,t,y) in training.items():
        centered = center(y,fit)
        tech = technical if key==K and technical is not None else np.zeros((len(fit),len(t)+1))
        cov = assay_noise(t,centered[fit],tech[fit])
        extra = 2*np.median(cov[:,0,1]-tech[fit,0])
        baseline = tech[:,0]+.5*extra
        error = baseline[:,None,None]+np.eye(len(t))[None]*(extra+tech[:,None,1:])
        if not np.allclose(error[fit],cov,rtol=1.e-10,atol=1.e-12):
            raise ArithmeticError('Noise model no longer matches study 604')
        # Preserve the upstream floating-point values exactly on their own rows.
        error[fit] = cov
        sources[key] = Source(t,centered,error,gains[key])
    return sources


def posterior(sources,anchor,query,history,delay,half,mode,fit=None):
    """Return conditional summaries on a unit-gain scale. Fit EM on the indicated genes."""
    blocks = list(sources)
    n = len(half)
    if mode=='anchored':
        blocks.append(Source(np.array([120]),anchor[:,None],np.full((n,1,1),.16**2),np.full(n,.6)))
    times = np.concatenate([s.times for s in blocks]+[query])
    ids = np.repeat(np.arange(len(blocks)),[len(s.times) for s in blocks])
    y = np.concatenate([s.y/s.gain[:,None] for s in blocks],axis=1)
    noise = np.zeros((n,len(ids),len(ids)))
    for i,block in enumerate(blocks):
        noise[np.ix_(np.arange(n),ids==i,ids==i)] = block.covariance/block.gain[:,None,None]**2
    z = cascade.shapes(history,times,delay,half)
    kernel = cascade.prior(z,times,mode)
    if fit is None:
        return cascade.estimate(y,noise,kernel,ids)
    scores,curves = zip(*(cascade.conditional(y,noise,kernel,ids,*params) for params in GRID))
    ll = np.column_stack(scores)
    means = np.stack(curves,axis=1)
    logp = np.zeros(len(GRID))
    for _ in range(40):
        mass = 1.+softmax(ll[fit]+logp,axis=1).sum(axis=0)
        logp = np.log(mass/mass.sum())
    weights = softmax(ll+logp,axis=1)
    median,mean = cascade.mixture(means,weights)
    dispersion = np.sqrt(np.sum((means-mean[:,None])**2*weights[:,:,None],axis=1))
    share = np.array([s for _,s in GRID])
    return mean,median,dispersion,weights[:,share>0].sum(1),weights@share


def balanced(values):
    return np.mean([np.mean([values[k] for k in group],axis=0) for group in programs(values)],axis=0)


def episode(sources,keys,anchor,query,history,delay,half,fit):
    """One predictor program in learning, both predictor programs in application."""
    blocks = {k:sources[k] for k in keys}
    before,now,after,hour2 = np.split(balanced({
        k:interpolate(s.y/s.gain[:,None],s.times,np.r_[query*.5,query,query*2,np.full(len(query),120)])
        for k,s in blocks.items()}),4,axis=1)
    def row(v):
        return np.broadcast_to(v[:,None],now.shape)
    features = dict(linear=now,before=before,after=after,hour2=hour2,anchor=row(anchor/.6),
                    log_delay=row(np.log(delay)),log_half=row(np.log(half)),time=np.broadcast_to(query,now.shape),
                    count=row(balanced({k:np.isfinite(s.y).mean(1) for k,s in blocks.items()})),
                    gain=row(balanced({k:s.gain for k,s in blocks.items()})),
                    noise=row(balanced({k:np.diagonal(s.covariance,axis1=1,axis2=2).mean(1)/s.gain**2
                                        for k,s in blocks.items()})))
    for mode in ('base','anchored','smooth'):
        base,median,spread,mass,share = posterior(blocks.values(),anchor,query,history,delay,half,mode,fit)
        features[mode] = base
        features[mode+'_moments'] = np.stack([median,spread,row(mass),row(share)],axis=-1)
    return features


def matrix(x,arm):
    mode = ('linear' if arm.startswith('linear_') else
            arm if arm in ('anchored','smooth') else 'base')
    base = x[mode]
    now,before,after = x['linear'],x['before'],x['after']
    sign = np.where(np.where(base==0,now,base)<0,-1.,1.)
    if arm=='residual':
        sign = np.ones_like(sign)
    signed = [before,now,after,x['hour2'],now-before,after-now,after+before-2*now,now-base]
    fixed = [abs(now),x['time'],x['log_delay'],x['log_half'],x['count'],x['noise'],x['gain']]
    if mode!='linear':
        median,spread,mass,share = x[mode+'_moments'].transpose(2,0,1)
        signed.extend([base,median,base-median])
        fixed.extend([spread,mass,share])
    if arm!='no_anchor':
        a = np.nan_to_num(x['anchor'])
        signed.append(a)
        fixed.extend([np.isfinite(x['anchor']),abs(a-x['hour2']),a*x['hour2']])
    offset = np.zeros_like(base) if arm in ('direct','linear_direct') else base
    return offset,sign,np.stack([v*sign for v in signed]+fixed,axis=2)


def labels(sources,keys,query,fit):
    rows = []
    for key in keys:
        src = sources[key]
        for j,t in enumerate(src.times):
            ids = np.flatnonzero(fit&np.isfinite(src.y[:,j]))
            if not len(ids):
                raise ValueError('Missing source clock')
            weight = np.full(len(ids),1./(len(keys)*len(src.times)*len(ids)))
            rows.append((ids,np.searchsorted(query,t),src.y[ids,j]/src.gain[ids],weight))
    return rows


def weighted_median(values,weights):
    order = np.argsort(values)
    position = np.searchsorted(np.cumsum(weights[order]),weights.sum()/2.)
    return values[order[position]]


def adjust(examples,target,arm,apply):
    rng = np.random.default_rng(626)
    features,changes,weights = [],[],[]
    for episode_x,rows in examples:
        base,direction,x = matrix(episode_x,arm)
        for ids,j,outcome,w in rows:
            if arm=='shuffled':
                ids = rng.permutation(ids)
            features.append(x[ids,j])
            changes.append((outcome-base[ids,j])*direction[ids,j])
            weights.append(w)
    w = np.concatenate(weights)
    response = np.concatenate(changes)
    base,direction,x = matrix(target,arm)
    if arm=='offset':
        correction = weighted_median(response,w)
    else:
        reg = HistGradientBoostingRegressor(loss='absolute_error',max_iter=96,learning_rate=.05,
            max_leaf_nodes=12,min_samples_leaf=64,l2_regularization=1.,max_bins=128,
            early_stopping=False,random_state=626)
        reg.fit(np.vstack(features),response,sample_weight=w/w.mean())
        correction = reg.predict(x[apply].reshape(-1,x.shape[-1])).reshape(base[apply].shape)
    return base[apply]+direction[apply]*correction


def fits(n,seed):
    parity = np.empty(n,int)
    parity[np.random.default_rng(seed).permutation(n)] = np.arange(n)%2
    return [parity!=j for j in (0,1)]


def corrections(training,gains,anchor,query,history,delay,half,technical):
    left,right = programs(training)
    out = {k:np.full((len(half),len(query)),np.nan) for k in ('base','median','linear',*ARMS)}
    for fit in fits(len(half),626):
        sources = prepare(training,gains,technical,fit)
        a = center(anchor[:,None],fit)[:,0]
        examples = []
        for predictors,hidden in ((left,right),(right,left)):
            q = np.unique(np.concatenate([sources[k].times for k in hidden]))
            x = episode(sources,predictors,a,q,history,delay,half,fit)
            examples.append((x,labels(sources,hidden,q,fit)))
        target = episode(sources,list(sources),a,query,history,delay,half,fit)
        out['base'][~fit] = target['base'][~fit]
        out['median'][~fit] = target['base_moments'][~fit,:,0]
        out['linear'][~fit] = target['linear'][~fit]
        for arm in ARMS:
            out[arm][~fit] = adjust(examples,target,arm,~fit)
    return out


def trees(training,gains,anchor,query,half,technical):
    """Adapt 623's two tree controls to the two eligible source programs and query clocks."""
    n = len(half)
    left,right = programs(training)
    out = {}
    for name,predictors,hidden in [('first_tree',left,right),('second_tree',right,left)]:
        out[name] = np.full((n,len(query)),np.nan)
        for fit in fits(n,623):
            shape = out[name].shape
            def tile(v):
                return np.broadcast_to(v[:,None],shape)
            columns = [np.broadcast_to(query,shape),tile(np.log(half))]
            currents = []
            for key in predictors:
                _,t,y = training[key]
                values = center(y,fit)/gains[key][:,None]
                for col in values.T:
                    columns.extend([tile(np.nan_to_num(col)),tile(~np.isfinite(col))])
                columns.extend([tile(gains[key]),tile(np.isfinite(y).sum(1))])
                before,now,after = (interpolate(values,t,query*f) for f in (.5,1.,2.))
                columns.extend([before,now,after,now-before,after-now,abs(now),before*now,now*after])
                currents.append(now)
                if key==K:
                    columns.extend(tile(v) for v in np.sqrt(technical).T)
            a = tile(np.nan_to_num(center(anchor[:,None],fit)[:,0])/.6)
            now = np.mean(currents,axis=0)
            columns.extend([a,tile(np.isfinite(anchor)),abs(a),a*now,abs(a-now)])
            x = np.stack(columns,axis=2)
            total = np.zeros(shape)
            count = np.zeros(n)
            for key in hidden:
                _,t,y = training[key]
                total += interpolate(center(y,fit)/gains[key][:,None],t,query)
                count += np.isfinite(y).any(1)
            label = total/np.where(count>0,count,np.nan)[:,None]
            use = fit[:,None]&np.isfinite(label)
            reg = ExtraTreesRegressor(n_estimators=128,max_depth=12,min_samples_leaf=24,
                                       max_features=.7,n_jobs=1,random_state=623)
            reg.fit(x[use],label[use])
            out[name][~fit] = reg.predict(x[~fit].reshape(-1,x.shape[2])).reshape((~fit).sum(),len(query))
    out['trees'] = .5*(out['first_tree']+out['second_tree'])
    return out


def forecast(training,gains,anchor,query,history,delay,half,technical):
    n = len(half)
    keys = sorted(training)
    genes = training[keys[0]][0]
    if (len(programs(training))!=2 or len(set(genes))!=n or anchor.shape!=(n,) or np.isinf(anchor).any()
            or np.any(query<=0) or np.any(np.diff(query)<=0) or (K in keys)!=(technical is not None)):
        raise ValueError('Incomplete training programs')
    for key,(g,t,y) in training.items():
        if (not np.array_equal(genes,g) or y.shape!=(n,len(t)) or np.isinf(y).any()
                or np.any(np.diff(t)<=0) or not np.isfinite(gains[key]).all() or np.any(gains[key]<=0)):
            raise ValueError('Invalid source')
    full = np.ones(n,bool)
    blocks = prepare(training,gains,technical,full)
    a = center(anchor[:,None],full)[:,0]
    plain = balanced({k:interpolate(y,t,query) for k,(_,t,y) in training.items()})
    out = {'zero':np.zeros_like(plain),'raw':plain,'raw_half':.5*plain}
    scaled = {k:(genes,s.times,s.y/s.gain[:,None]) for k,s in blocks.items()}
    out['scaled'] = balanced({k:interpolate(y,t,query) for k,(_,t,y) in scaled.items()})
    out['kinetic'] = kinetic(dict(zip(genes,half,strict=True)),list(scaled.values()),genes,query)
    settings = [('observer','observer'),('observer_plain','kinetic'),('observer_anchor','observer')]
    for label,mode in settings:
        sources = list(blocks.values())
        if label=='observer_anchor':
            sources.append(Source(np.array([120]),a[:,None],np.full((n,1,1),.16**2),np.full(n,.6)))
        out[label] = sensor_prediction([(genes,s.times,s.y) for s in sources],
            [s.covariance for s in sources],half,query,[s.gain for s in sources],np.ones(n),mode)
    def infer(mode):
        return posterior(blocks.values(),a,query,history,delay,half,mode)
    out['cascade'],out['cascade_mean'] = infer('anchored')
    out['cascade_no_anchor'] = infer('base')[0]
    out['cascade_smooth'] = posterior([*blocks.values(),Source(np.array([120]),a[:,None],
        np.full((n,1,1),.16**2),np.full(n,.6))],a,query,history,delay,half,'smooth')[0]
    out.update(trees(training,gains,anchor,query,half,technical))
    out.update(corrections(training,gains,anchor,query,history,delay,half,technical))
    if len(out)!=28 or not all(v.shape==plain.shape and np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError('Incomplete triangulation forecasts')
    return {'tri_'+k:v for k,v in out.items()}
