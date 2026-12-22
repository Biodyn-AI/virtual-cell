"""Retrospective donor-balanced CDF mixture diagnostics from released score matrices only."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ADAPTED = 'adapted'
DEPTH = 'depth_corrected'
BASE = 'plus_dpt_0.0001'


def distances(left,right,half):
    return 2*(left+right)-4*half


def blend(left,right,d,w):
    return (1-w)*left+w*right-w*(1-w)*d


def optimum(left,right,d):
    ratio = np.divide(np.asarray(left)-right,d,out=np.zeros_like(d,dtype=float),where=np.asarray(d)>1e-14)
    return np.clip(.5*(1+ratio),0,1)


def gram(singles,pairs):
    """Recover inner products of CDF errors from every saved 50/50 mixture."""
    n = singles.shape[-1]
    result = np.zeros((*singles.shape,n))
    i,j = np.triu_indices(n,1)
    result[...,i,j] = 2*pairs-.5*(singles[...,i]+singles[...,j])
    result[...,j,i] = result[...,i,j]
    result[...,np.arange(n),np.arange(n)] = singles
    return result


def fit_simplex(matrix):
    n = len(matrix)
    # Subtracting a common constant leaves the objective unchanged up to a constant.
    centered = matrix-matrix.min()
    sol = minimize(lambda w:(w@centered@w,2*centered@w),np.full(n,1/n),jac=True,
                   method='SLSQP',bounds=[(0,1)]*n,
                   constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)},
                   options={'ftol':1e-12,'maxiter':1500})
    if not sol.success:
        raise ValueError(sol.message)
    w = np.maximum(0,sol.x)
    return w/w.sum()


def projection(b,a,p,half,pb,pa):
    """Project P-B onto A-B. All three pairwise distances cancel the observed value."""
    d = distances(b,a,half)
    offset = distances(p,b,pb)-distances(p,a,pa)
    if np.any(d<=1e-14):
        raise ValueError('Adapted and baseline CDFs must be distinct for this contrast')
    t = .5*(1+offset/d)
    return t, lambda g:p+g*(a-b+offset)+g*g*d


def fit_line(line):
    return optimum(*(part.mean(axis=0) for part in line))


def adaptive_weights(features,query,line,penalty,draws=None):
    """Fit the adapted fraction with squared CDF loss and standardized ridge slopes."""
    p,a,d = line
    z = (features-features.mean(0))/features.std(0)
    q = (query-features.mean(0))/features.std(0)
    x = np.column_stack((np.ones(len(z)),z))
    weights = np.full((1,len(z)),1/len(z)) if draws is None else draws
    lhs = (weights @ ((x*d[:,None])[:,:,None]*x[:,None,:]).reshape(len(x),-1))
    lhs = lhs.reshape(len(weights),x.shape[1],x.shape[1])
    # Penalizing raw slopes by their resampled feature variance is equivalent
    # to standardizing each bootstrap sample. The intercept stays unpenalized.
    i = np.arange(1,x.shape[1])
    lhs[:,i,i] += penalty*(weights@(z*z)-(weights@z)**2)
    rhs = weights @ (x*((p+d-a)/2)[:,None])
    coef = np.linalg.solve(lhs,rhs[...,None])[...,0]
    fraction = np.clip(coef[:,[0]] + coef[:,1:]@q.T,0,1)
    return fraction[0] if draws is None else fraction


def _score_features(b,a,p,h,pb,pa):
    slope,correct = projection(b,a,p,h,pb,pa)
    dpa,dba = distances(p,a,pa),distances(b,a,h)
    residual = distances(p,b,pb)-slope**2*dba
    if not np.all(np.minimum(np.minimum(dpa,dba),residual)>1e-14):
        raise ValueError('Degenerate calibration forecasts')
    features = np.column_stack((np.log(dpa),np.log(dba),slope,np.log(residual)))
    return features,(p,a,dpa),correct


def _pooled_blends(sites):
    """Use a half unit of mass per laboratory. Do not penalize the intercept."""
    features,lines,masses = [],[],[]
    for lab in ('Cambridge','Oxford'):
        site = sites[lab]
        columns = [site['previous_methods'].index(k) for k in
                   (BASE,ADAPTED,DEPTH,BASE+'+'+ADAPTED,BASE+'+'+DEPTH,ADAPTED+'+'+DEPTH)]
        scores = np.asarray([[row[i] for i in columns] for row in site['previous_scores']])
        x,line,_ = _score_features(*scores.T)
        features.append(x)
        lines.append(line)
        masses.append(np.full(len(x),.5/len(x)))
    x,mass = np.vstack(features),np.concatenate(masses)
    p,a,d = np.hstack(lines)
    mean = mass@x
    scale = np.sqrt(mass@((x-mean)**2))
    if np.any(scale<=1e-14):
        raise ValueError('Constant calibration feature')
    z = np.column_stack((np.ones(len(x)),(x-mean)/scale))
    lhs = z.T@((mass*d)[:,None]*z)
    rhs = z.T@(mass*(p+d-a)/2)
    spec = {}
    for penalty in (.001,.005):
        beta = np.linalg.solve(lhs+penalty*np.diag([0,1,1,1,1]),rhs)
        spec[f'ridge_mix_{penalty:g}'] = dict(mean=mean.tolist(),scale=scale.tolist(),
                                              coefficients=beta.tolist())
    return spec


def fit_adaptive_blends(directory=Path('results')):
    """Fit both deployment rules on Cambridge and Oxford family 209 scores."""
    with gzip.open(Path(directory)/'repeat_surface_depth_scores.json.gz') as stream:
        return _pooled_blends(json.load(stream)['sites'])


def predict_adaptive_blends(depth,adapted,base,spec):
    """Issue a float32 CDF per rule for one donor using only D, A and B forecasts."""
    p,a,b = (np.asarray(f,dtype=float) for f in (depth,adapted,base))
    for f in (p,a,b):
        if f.shape!=p.shape or f.ndim!=3 or f.shape[1:]!=(7,64) or not f.size:
            raise ValueError('Expected matching cell by 7 by 64 forecasts')
        if not (np.isfinite(f).all() and f.min()>=0 and f.max()<=1 and np.diff(f).min()>=0):
            raise ValueError('Expected valid CDFs')
    grid = np.unique(np.r_[np.arange(16),np.rint(np.geomspace(16,2048,49))]).astype(int)
    width = np.diff(np.log1p(grid))
    def inner(x,y):
        return np.mean((x*y)@width)
    u,v = a-b,p-b
    dba,dpa = inner(u,u),inner(p-a,p-a)
    t = inner(v,u)/dba if dba>1e-14 else 0.
    residual = inner(v-t*u,v-t*u)
    # Use the intercept when any log distance is undefined.
    features = None
    if min(dpa,dba,residual)>1e-14:
        features = np.array([np.log(dpa),np.log(dba),t,np.log(residual)])
    forecasts = {}
    for name,model in spec.items():
        beta = np.asarray(model['coefficients'])
        z = np.zeros(4) if features is None else (features-model['mean'])/model['scale']
        w = np.clip(beta[0]+beta[1:]@z,0.,1.)
        forecasts[name] = ((1-w)*p+w*a).astype(np.float32)
    return forecasts


def continuous_pairs(names,field,source_average):
    """Optimize each recoverable pair separately, using the opposite site's mean loss."""
    lookup = {name:i for i,name in enumerate(names)}
    pairs = [k for k in names if '+' in k]
    i,j = np.array([[lookup[u] for u in k.split('+')] for k in pairs]).T
    k = [lookup[name] for name in pairs]
    def line(loss):
        a,b = loss[...,i],loss[...,j]
        return a,b,distances(a,b,loss[...,k])
    source = line(source_average)
    weights = optimum(*source)
    fitted = blend(*source,weights)
    transferred = blend(*line(field),weights)
    def best(loss):
        idx = int(loss.argmin())
        return dict(pair=pairs[idx],second_weight=weights[idx],loss=loss[idx])
    stats = dict(pairs=len(pairs),source_best=best(fitted),receiving_best=best(transferred.mean(0)))
    return stats,dict(zip(pairs,transferred.T))


def read_site(s,old,specialist):
    """Match all saved family-208 columns. Resolve the union of both family-209 contests."""
    assert s['donors']==old['donors']
    idx = {name:i for i,name in enumerate(s['methods'])}
    previous = {name:i for i,name in enumerate(s['previous_methods'])}
    assert len(idx)==len(previous)==4561 and s['methods'][-1]==DEPTH
    scores = np.asarray(s['scores'])
    markers = np.asarray(s['marker_scores'])
    prior = np.asarray(s['previous_scores'])
    np.testing.assert_allclose(markers.mean(1),scores,atol=1e-12,rtol=0.)
    reference = [idx[k] for k in old['methods']]
    np.testing.assert_allclose(scores[:,reference],old['scores'],atol=1e-12,rtol=0.)
    np.testing.assert_allclose(markers[:,:,reference],old['marker_scores'],atol=1e-12,rtol=0.)
    shared = list(idx.keys() & previous.keys())
    np.testing.assert_allclose(scores[:,[idx[k] for k in shared]],
                               prior[:,[previous[k] for k in shared]],atol=1e-12,rtol=0.)
    added = [name for name in previous if name not in idx]
    names = s['methods']+added
    field = np.column_stack((scores,prior[:,[previous[k] for k in added]]))
    assert len(names)==4655
    assert specialist['donors']==s['donors'] and specialist['added'][0]=='cytovi'
    names += specialist['added']
    field = np.column_stack((field,specialist['additional_scores']))
    assert len(set(names))==4752
    # The current nominee's pairs exist only as pooled losses. Use the other 95
    # singles for marker-specific models. They include all older reference methods.
    singles = s['methods'][:95]
    candidates = [k for k in singles if k!=ADAPTED]
    mix = [idx['+'.join(sorted((k,ADAPTED),key=idx.get))] for k in candidates]
    left = markers[:,:,[idx[k] for k in candidates]]
    right = markers[:,:,idx[ADAPTED],None]
    line = left,right,distances(left,right,markers[:,:,mix])
    chosen = candidates.index(BASE)
    b,a,h,p = (scores[:,idx[k]] for k in (BASE,ADAPTED,BASE+'+'+ADAPTED,DEPTH))
    pa,pb = (prior[:,previous[k+'+'+DEPTH]] for k in (ADAPTED,BASE))
    features,depth,correct = _score_features(b,a,p,h,pb,pa)
    site_slope = projection(*(v.mean() for v in (b,a,p,h,pb,pa)))[0]
    marker_gram = gram(markers[:,:,:95],markers[:,:,95:-1])
    # Add the specialist using its 50/50 pairs. Only compact + depth is absent.
    overall_names = ['cytovi']+s['previous_methods'][:95]
    overall_gram = gram(field[:,[names.index(k) for k in overall_names]],
                        field[:,[names.index(k+'+'+v) for i,k in enumerate(overall_names)
                                 for v in overall_names[i+1:]]])
    return dict(names=names,field=field,donors=len(field),bases=candidates,line=line,
                base=(line[0][...,chosen],line[1][...,0],line[2][...,chosen]),
                depth=depth,features=features,slope=features[:,2],correct=correct,site_slope=site_slope,
                delta=markers[:,:,idx[DEPTH]]-markers[:,:,mix[chosen]],
                marker_gram=marker_gram,overall_gram=overall_gram,
                marker_names=singles,overall_names=overall_names)


def train(site):
    line = site['line']
    mean = tuple(v.mean(0) for v in line)
    by_marker = optimum(*mean)
    average = tuple(v.mean(0) for v in mean)
    common = optimum(*average)
    best = int(blend(*average,common).argmin())
    best_markers = blend(*mean,by_marker).argmin(1)
    marker_weights = np.stack([fit_simplex(g) for g in site['marker_gram'].mean(0)])
    return dict(common=common,by_marker=by_marker,best=best,best_markers=best_markers,
                direct=fit_line(site['depth']),convex=fit_simplex(site['overall_gram'].mean(0)),
                marker_convex=marker_weights)


def bootstrap(site,rng,draws=8192):
    n = site['donors']
    weights = rng.multinomial(n,[1/n]*n,draws)/n
    best = np.full(draws,np.inf)
    field = site['field']
    for start in range(0,len(site['names']),64):
        best = np.minimum(best,(weights @ field[:,start:start+64]).min(1))
    site['resampling'] = weights,best
    site['direct_draws'] = optimum(*(weights@v for v in site['depth']))


def summary(site,loss,refit=None):
    weights,resampled = site['resampling']
    best = site['field'].mean(0).min()
    gain = best-loss.mean()
    delta = resampled-(weights@loss if refit is None else refit)
    return dict(error=float(loss.mean()),gain=float(gain),percent=float(100*gain/best),
                interval95=np.percentile(delta,[2.5,97.5]).tolist(),
                interval97_5=np.percentile(delta,[1.25,98.75]).tolist())


def evaluate(site,source,shared):
    """All transferred coefficients and baseline selections come from the opposite site."""
    assert source['bases']==site['bases']
    assert source['overall_names']==site['overall_names'] and source['marker_names']==site['marker_names']
    fit = source['fit']
    pairs,extended = continuous_pairs(site['names'],site['field'],source['field'].mean(0))
    k = site['bases'].index(BASE)
    p,a,d = site['depth']
    weights,_ = site['resampling']
    forecast = dict(half=blend(*site['base'],.5).mean(1),
                    plus_source=blend(*site['base'],fit['common'][k]).mean(1),
                    plus_source_markers=blend(*site['base'],fit['by_marker'][:,k]).mean(1),
                    depth_source=blend(p,a,d,fit['direct']),depth_shared=blend(p,a,d,shared),
                    depth_quarter=blend(p,a,d,.25),depth_thirty=blend(p,a,d,.30),
                    depth_local_optimum=blend(p,a,d,site['fit']['direct']),
                    affine_source=site['correct'](fit['common'][k]-source['site_slope']),
                    affine_centered=site['correct'](.5-site['slope']))
    forecast['selected_base_source'] = blend(*site['line'],fit['common'])[:,:,fit['best']].mean(1)
    selected = blend(*site['line'],fit['by_marker'])
    forecast['selected_markers_source'] = selected[:,np.arange(7),fit['best_markers']].mean(1)
    w = fit['convex']
    forecast['simplex_source'] = np.einsum('i,nij,j->n',w,site['overall_gram'],w)
    w = fit['marker_convex']
    forecast['simplex_markers_source'] = np.einsum('mi,nmij,mj->nm',w,site['marker_gram'],w).mean(1)
    for label in ('depth_quarter','depth_shared','simplex_source','simplex_markers_source'):
        extended[label] = forecast[label]
    comparisons = {name:summary(site,loss) for name,loss in forecast.items()}
    refit = blend(weights@p,weights@a,weights@d,source['direct_draws'])
    comparisons['depth_refit_source'] = summary(site,forecast['depth_source'],refit)

    # The donor inputs are only distances between forecasts. They can be
    # computed at deployment without the receiving target counts.
    x,q = source['features'],site['features']
    sx,_ = source['resampling']
    geometry = {}
    for penalty in (0.,.001,.005,.01,.05):
        local = adaptive_weights(x,q,source['depth'],penalty)
        loss = blend(p,a,d,local)
        name = f'{penalty:g}'
        extended['ridge_'+name] = loss
        geometry[name] = dict(mean=local.mean(),range=[local.min(),local.max()],
                              **summary(site,loss))
        if penalty==.001:
            resampled = adaptive_weights(x,q,source['depth'],penalty,sx)
            refit = (weights*blend(p,a,d,resampled)).sum(1)
            comparisons['geometry_refit_source'] = summary(site,loss,refit)
    for name,i in [('distance_only',0),('projection_only',2)]:
        local = adaptive_weights(x[:,[i]],q[:,[i]],source['depth'],.001)
        extended[name] = blend(p,a,d,local)
        geometry[name] = dict(mean=local.mean(),**summary(site,extended[name]))

    # Challenge the exploratory 30% rule with the other valid variants examined
    # in this analysis. The old bank remains eligible in every donor resample.
    additional = np.column_stack(list(extended.values()))
    best = site['resampling'][1].copy()
    for start in range(0,len(extended),64):
        best = np.minimum(best,(weights @ additional[:,start:start+64]).min(1))
    field = np.column_stack((site['field'],additional))
    stress = summary(dict(field=field,resampling=(weights,best)),forecast['depth_thirty'])
    stress.update(columns=field.shape[1],winner=(site['names']+list(extended))[field.mean(0).argmin()])

    own = site['fit']
    base_weights = np.column_stack((own['common'],own['by_marker'].T)).round(5)
    winner = int(site['field'].mean(0).argmin())
    assert site['names']==source['names']
    return dict(donors=site['donors'],winner=site['names'][winner],winner_loss=site['field'][:,winner].mean(),
                base_weights=base_weights.tolist(),depth_weight=own['direct'],geometry=geometry,
                continuous_pairs=pairs,depth_thirty_expanded=stress,
                depth_weight_interval95=np.percentile(site['direct_draws'],[2.5,97.5]).tolist(),
                best_base=site['bases'][own['best']],best_weight=own['common'][own['best']],
                marker_base_names=[site['bases'][i] for i in own['best_markers']],
                marker_base_weights=own['by_marker'][np.arange(7),own['best_markers']].tolist(),
                simplex={k:v for k,v in zip(site['overall_names'],own['convex']) if v>1e-6},
                depth_error=p.mean(),depth_minus_half=site['delta'].mean(0).tolist(),
                effective_weight=site['site_slope'],
                projected_line_error=blend(*site['base'],site['site_slope']).mean(),
                own_plus_weight_error=blend(*site['base'],own['common'][k]).mean(),
                own_plus_markers_error=blend(*site['base'],own['by_marker'][:,k]).mean(),
                comparisons=comparisons)


def main():
    directory = Path('results')
    def load(label):
        with gzip.open(directory/f'repeat_surface_{label}_scores.json.gz') as stream:
            return json.load(stream)
    current,old = load('depth'),load('confirmation')
    with gzip.open(directory/'repeat_surface_specialist.json.gz') as stream:
        specialist = json.load(stream)
    with (directory/'repeat_surface_depth_scores.json.gz').open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==specialist['symmetric_sha256']
    markers = current['markers']
    assert markers==old['markers'] and current['protocol']==209 and old['protocol']==208
    adaptive_spec = _pooled_blends(current['sites'])
    rng = np.random.default_rng(202612)
    sites = {}
    for name in ('Cambridge','Oxford'):
        site = sites[name] = read_site(current['sites'].pop(name),old['sites'].pop(name),
                                       specialist['sites'].pop(name))
        site['fit'] = train(site)
        bootstrap(site,rng)
    common = optimum(*(np.mean([s['depth'][i].mean() for s in sites.values()]) for i in range(3)))
    results = dict(status='Retrospective only',markers=markers,field=4752,bases=sites['Oxford']['bases'],
                   adaptive_spec=adaptive_spec,
                   weight_columns=['pooled',*markers],
                   checked_confirmation=2081,draws=8192,seed=202612,depth_shared=common,sites={})
    for name,site in sites.items():
        source = sites['Cambridge' if name=='Oxford' else 'Oxford']
        results['sites'][name] = evaluate(site,source,common)
    (directory/'repeat_panel_weight_check.json').write_text(json.dumps(results,separators=(',',':'),allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
