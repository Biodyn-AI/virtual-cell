"""Inference from gene-body transit and downstream storage in human cells."""
import numpy as np
from scipy.special import expit

MODES = ('elongation','no_external','no_simulation','no_promoter','no_early','no_distal',
         'no_histone','no_body','histone_only','small','large','independent','uncentered',
         'alternative','slow','fast','no_travel','uniform_rna','no_assembly','unlimited','shuffle')
CHANNELS = ('promoter','early_body','distal','acetyl')


def body_positions(genes,regions):
    """Five equal-mass quantile locations in each disjoint gene-body window."""
    out = np.zeros((len(genes),2,5))
    for i,name in enumerate(genes):
        if name not in regions:
            continue
        rec = regions[name]
        for j,key in enumerate(CHANNELS[1:3]):
            parts = rec[key]
            if not parts:
                continue
            if rec['strand']=='-':
                parts = [(rec['end']-b,rec['end']-a) for a,b in reversed(parts)]
            else:
                parts = [(a-rec['start'],b-rec['start']) for a,b in parts]
            left,right = np.array(parts).T
            cumulative = np.cumsum(right-left)
            x = np.arange(.1,1.,.2).round(2)*cumulative[-1]
            section = np.searchsorted(cumulative,x,side='right')
            out[i,j] = right[section]-(cumulative[section]-x)
    return out


def observe(clock,positions,speed):
    n = len(positions)
    op = np.zeros((n,11,len(clock)))
    ix = np.arange(n)
    for k,t in enumerate((20,60,20,60,20,60,20,40,60,120,240)):
        if k<2 or k>=6:
            op[:,k,list(clock).index(t)] = .6 if k<2 else .5
            continue
        for distance in positions[:,k//2-1,:].T:
            time = np.maximum(0,t-distance/speed)
            col = np.maximum(1,np.searchsorted(clock,time))
            fraction = (time-clock[col-1])/(clock[col]-clock[col-1])
            op[ix,k,col-1] += .2*(1-fraction)
            op[ix,k,col] += .2*fraction
    return op


def rotate(y):
    rng = np.random.default_rng(685)
    ids = np.arange(len(y))
    masks = np.isfinite(y)@(2**np.arange(y.shape[1]))
    for key in np.unique(masks):
        use = masks==key
        ids[use] = rng.permutation(ids[use])
    return ids


def measurements(pol,hist,mode):
    """Build the four observation blocks, including common-reference noise."""
    estimates = []
    center = []
    n = len(pol['genes'])
    noise = np.zeros((n,11,11))
    key = 'sensitivity' if mode=='alternative' else 'log2fc'
    start = 0
    for name,floor in zip(CHANNELS,(.25,.15,.25,.20)):
        assay = hist if name=='acetyl' else pol
        j = list(assay['names']).index(name)
        clock = assay['minutes']
        c = assay['counts'][j]
        y = assay[key][j].copy()
        use = (c>=10).all(1)
        if not use.any():
            raise ValueError('No reliable reference for '+name)
        shift = np.median(y[use],0)
        center.extend(shift.tolist())
        if mode!='uncentered':
            y -= shift
        estimates.append(y)
        stop = start+y.shape[1]
        pooled = np.stack([np.nansum(c[:,clock==t],1) for t in np.unique(clock)],1)
        variance = 1./((pooled+1)*np.log(2.)**2)
        v = noise[:,start:stop,start:stop]
        if mode!='independent':
            v[:] = variance[:,0,None,None]
        diag = np.arange(stop-start)
        v[:,diag,diag] = variance[:,0:1]+variance[:,1:]+floor**2
        start = stop
    y = np.column_stack(estimates)
    if mode=='shuffle':
        ids = rotate(y)
        y,noise = y[ids],noise[ids]
    omit = {'no_promoter':(0,2),'no_early':(2,4),'no_distal':(4,6),'no_histone':(6,11),
            'no_body':(2,6),'histone_only':(0,6),'no_external':(0,11)}
    if mode in omit:
        a,b = omit[mode]
        y[:,a:b] = np.nan
    return y,noise,center


def covariance(t):
    envelope = -np.expm1(-t/8.)
    lag = abs(t[:,None]-t[None,:])
    return np.outer(envelope,envelope)*.5*(np.exp(-lag/35.)+np.exp(-lag/125.))


def condition(mean,kernel,op,y,noise,mode):
    """Two per-gene Gaussian posteriors, mixed by their marginal likelihoods."""
    if np.isinf(y).any() or not np.isfinite(mean).all() or np.any(mean[:,0]):
        raise ValueError('Invalid log response')
    mask = np.isfinite(y)
    h = op*mask[:,:,None]
    error = np.where(mask,y,0.)-(h@mean[:,:,None])[:,:,0]
    # Give a missing row a neutral unit determinant and no covariance with data.
    r = noise*mask[:,:,None]*mask[:,None,:]+np.eye(y.shape[1])*(~mask)[:,:,None]
    cross = kernel@h.transpose(0,2,1)
    raw = h@cross
    fits,log_likelihood = [],[]
    for scale in (.12,.8):
        v = r+scale**2*raw
        a = np.linalg.solve(v,error[:,:,None])
        sign,logdet = np.linalg.slogdet(v)
        if (sign!=1).any():
            raise ArithmeticError('Invalid Gaussian covariance')
        fits.append(mean+scale**2*(cross@a)[:,:,0])
        log_likelihood.append(-.5*(logdet+(error*a[:,:,0]).sum(1)))
    prob = expit(log_likelihood[1]-log_likelihood[0]-np.log(9.))
    if mode in ('small','large'):
        prob.fill(float(mode=='large'))
    return np.clip(fits[0]+prob[:,None]*(fits[1]-fits[0]),-4,4),prob


def ramp(dt,rate):
    """First-order filter applied to a unit ramp beginning at zero."""
    return dt+np.expm1(-dt*rate)/rate


def mature(knots,values,delays,rates,times):
    """Exact RNA response for fold-linear segments, after a gene-specific transit."""
    if (np.any(delays<0) or np.any(rates<=0) or np.any(values<=0)
            or not np.all(values[:,0]==1.) or np.any(np.diff(knots)<=0)
            or times[-1]>knots[-1] or times[0]!=0 or knots[0]!=0):
        raise ValueError('Invalid transit')
    slopes = np.diff(values,axis=1)/np.diff(knots)
    at_knots = np.ones_like(values)
    for i,dt in enumerate(np.diff(knots)):
        at_knots[:,i+1] = (at_knots[:,i]+(values[:,i]-at_knots[:,i])*(-np.expm1(-dt*rates))
                           +slopes[:,i]*ramp(dt,rates))
    rows = np.arange(len(values))
    out = np.empty((len(times),len(values)))
    for i,t in enumerate(times):
        local = np.maximum(t-delays,0.)
        j = np.maximum(0,np.searchsorted(knots,local)-1)
        dt = local-knots[j]
        original = at_knots[rows,j]
        out[i] = (original+(values[rows,j]-original)*(-np.expm1(-dt*rates))
                  +slopes[rows,j]*ramp(dt,rates))
    return out


def occupancy(net,rna,unlimited=False):
    """Find a common free fraction by Newton iterations from the lower bound."""
    if unlimited:
        return rna.copy(),np.full(len(rna),.25)
    f = np.zeros((len(rna),1))
    ratio = .25*(1.-net.q)/net.q
    budget = .75*net.w/net.q
    for _ in range(16):
        denom = ratio+f
        bound = rna*f/denom
        residual = f[:,0]+bound@budget-1.
        if abs(residual).max()<1.e-12:
            break
        f[:,0] -= residual/(1.+(rna*ratio/denom**2)@budget)
    if (np.any(f<=0) or np.any(f>1) or np.any(bound<0) or np.any(bound>rna)
            or abs(residual).max()>=1.e-12):
        raise ArithmeticError('Ribosome balance failed')
    return bound/net.q,f[:,0]


def proteins(net,links,bound,times,no_assembly):
    """Relax both retained and short-lived stocks under interpolated production."""
    ids = np.flatnonzero(links.getnnz(1)>0)
    peer = links[ids]
    speed = net.s[ids]+np.log(2.)/120.
    factor = net.s[ids]/speed
    protein = np.ones_like(bound)
    excess = np.zeros((len(times),len(ids)))
    retained = protein[0].copy()
    old,fast = retained.copy(),excess[0]
    for i,dt in enumerate(np.diff(times),1):
        stable = bound[i].copy()
        lost = np.zeros(len(ids))
        if not no_assembly:
            available = np.exp2(peer@np.log2(stable))
            lost = .5*np.maximum(0.,stable[ids]-available)
            stable[ids] -= lost
        retained += (old-retained)*(-np.expm1(-dt*net.s))+(stable-old)*ramp(dt,net.s)/dt
        new = factor*lost
        excess[i] = (excess[i-1]+(fast-excess[i-1])*(-np.expm1(-dt*speed))
                     +(new-fast)*ramp(dt,speed)/dt)
        protein[i] = retained
        protein[i,ids] += excess[i]
        old,fast = stable,new
    return protein,excess
