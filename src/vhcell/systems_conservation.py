"""Cross-cell-line EGF inference. Keep every MCF10A response outside this module."""
import numpy as np

AT = np.array([5,10,15,30,45,60,90])
OUT = np.array([0,5,10,15,20,30,40,60,90])
CENTER = np.array([.05,.2,.8,3.2])
DOSES = np.array([.1,.5,1.])
DIRECT = (1,5,10,25,50,100)
SCALES = (10,25,50,200)
SIGNALS = ('conserved','zero',*(f'mean{i}' for i in DIRECT),'low','mid','high',
           'center','contrast','from5','rank1','rank3','ramp','raw','no_projection',
           'no_gate','neutral','permute_clocks','strict','permute_profiles','absolute',
           'reverse','linear','equiv_low','equiv_mid',*(f'scale{i}' for i in SCALES))


def basis(driver,switch,processing,half):
    """Propagate a unit signal using three causal filters. Normalize only at the end."""
    rates = np.stack([switch,processing,half/np.log(2)])
    if (rates.ndim!=2 or not (np.isfinite(rates)&(rates>0)).all()
            or driver.shape[1]!=3 or driver[0,0]!=0 or driver[-1,0]<90
            or not np.isfinite(driver).all() or np.any(np.diff(driver[:,0])<=0)):
        raise ValueError('Malformed time constants or forcing')
    mid = np.arange(90)+.5
    drives = np.stack([np.interp(mid,driver[:,0],signal) for signal in driver[:,1:].T],1)
    drives = np.maximum(0.,drives)
    if np.any(drives.max(0)<=0):
        raise ValueError('Degenerate kinase')
    drives /= drives.max(0)
    drives = np.column_stack([drives,drives*np.exp(-mid[:,None]/20.)])
    a,b,c = -np.expm1(-1/rates[:,:,None])
    curves = np.zeros((91,len(switch),4))
    promoter = precursor = curves[0]
    for i,signal in enumerate(drives):
        new = promoter+a*(signal-promoter)
        forming = precursor+b*((promoter+new)/2-precursor)
        curves[i+1] = curves[i]+c*((precursor+forming)/2-curves[i])
        promoter,precursor = new,forming
    curves /= curves.max(0)
    return curves.transpose(1,2,0)


def likelihood(x,y,v,sd,project):
    """Rank-one Gaussian marginal likelihood ratio versus a zero response.

    Projecting the constant avoids treating the single control as 21 independent
    measurements. Its determinant cancels when comparing hypotheses.
    """
    if project:
        x = x-x.mean(2,keepdims=True)
        y = y-y.mean(1,keepdims=True)
    norms = (np.einsum('gij,gij->gi',x,x)/v[:,None])[:,:,None]
    product = (np.einsum('gij,gj->gi',x,y)/v[:,None])[:,:,None]
    denom = 1+norms*sd**2
    mean = product*sd**2/denom
    return (product*mean-np.log(denom))/2,mean


def fit(y,curves,project=True):
    """Mixture over kinase, adaptation, dose response and effect magnitude."""
    n = len(y)
    delta = np.diff(y,axis=1).reshape(n,-1)
    var = (np.median(abs(delta),axis=1)/(.67449*np.sqrt(2.)))**2
    var = np.maximum(.03**2,(var+np.median(var))/2)
    k = np.array([0,.1,1.])[:,None]
    dose = DOSES*(1+k)/(k+DOSES)
    x = np.einsum('gpt,ad->gpadt',curves[:,:,AT],dose).reshape(n,-1,21)
    logs,means = likelihood(x,y.reshape(n,21),var,CENTER,project)
    all_logs = np.column_stack([np.zeros(n),logs.reshape(n,-1)])
    relative = np.exp(all_logs-all_logs.max(1,keepdims=True))
    start = np.full(relative.shape[1],.05/(relative.shape[1]-1))
    start[0] = .95
    weights = start
    for i in range(41):
        post = relative*weights
        post /= post.sum(1,keepdims=True)
        if i<40:
            weights = (post.sum(0)+start)/(n+1)
    signs = np.sum(post[:,1:].reshape(means.shape)*means,axis=2)
    gains = signs.reshape(n,curves.shape[1],len(k))@dose
    return np.einsum('gpd,gpt->gdt',gains,curves[:,:,OUT]),weights,1-post[:,0]


def interpolate(y):
    # All measured samples use the same donor schedule.
    weights = np.array([np.interp(OUT,np.r_[0,AT],row) for row in np.eye(8)[1:]])
    return y@weights


def complete(y):
    mask = np.isfinite(y).all((1,2))
    if (y.ndim!=3 or y.shape[1:]!=(3,7) or mask.sum()<3
            or not np.isnan(y[~mask]).all()):
        raise ValueError('Incomplete series')
    return mask


def scheme(raw,strict,driver,rates):
    mask = complete(raw)
    valid = complete(strict)
    if np.any(valid&~mask) or rates.shape!=(len(raw),4) or not np.isfinite(rates).all():
        raise ValueError('Incomplete gene context or probe roster')
    y = raw[mask]
    n = len(y)
    switch,processing,half,gate = rates[mask].T
    curves = basis(driver,switch,processing,half)
    rng = np.random.default_rng(650)
    idx = rng.permutation(n)
    center = y-np.median(y,axis=0)
    d = center.mean(1)
    pred = {'zero':np.zeros((n,len(OUT))),'center':interpolate(d),
            'contrast':interpolate(y[:,2]-y[:,0]),'from5':interpolate(d-d[:,:1])}
    pred.update({f'mean{i}':interpolate(y.mean(1))*i/100 for i in DIRECT})
    for j,key in enumerate(('low','mid','high')):
        pred[key] = interpolate(y[:,j])
    u,s,vt = np.linalg.svd(d-d.mean(1,keepdims=True),full_matrices=False)
    for rank in (1,3):
        z = (u[:,:rank]*s[:rank])@vt[:rank]
        pred['rank'+str(rank)] = interpolate(z-z[:,:1])
    inferred,prior,activity = fit(center,curves)
    pred['no_gate'] = inferred[:,2]
    base = inferred[:,2]*(2*gate[:,None])
    pred.update(conserved=base,equiv_low=inferred[:,0]*(2*gate[:,None]),
                equiv_mid=inferred[:,1]*(2*gate[:,None]),reverse=-base,
                absolute=abs(base),linear=base[:,[-1]]*(OUT/90),
                permute_profiles=base[rng.permutation(n)])
    pred.update({f'scale{i}':base*i/100 for i in SCALES})
    pred['raw'] = fit(y,curves,False)[0][:,2]*(2*gate[:,None])
    pred['no_projection'] = fit(center,curves,False)[0][:,2]*(2*gate[:,None])
    pred['permute_clocks'] = fit(center,curves[idx])[0][:,2]*(2*gate[idx,None])
    ordinary = basis(driver,*[np.full(n,t) for t in (5.,10.,240.)])
    pred['neutral'] = fit(center,ordinary)[0][:,2]
    ramp = np.broadcast_to(np.arange(91)/90,(n,1,91))
    pred['ramp'] = fit(center,ramp)[0][:,2]
    high_quality = strict[valid]
    centered_strict = high_quality-np.median(high_quality,axis=0)
    fitted = fit(centered_strict,curves[valid[mask]])[0][:,2]
    pred['strict'] = np.zeros_like(base)
    pred['strict'][valid[mask]] = fitted*(2*gate[valid[mask],None])
    if set(pred)!=set(SIGNALS):
        raise ValueError('Model roster changed')
    output = {}
    for key in SIGNALS:
        arr = np.zeros((len(raw),len(OUT)))
        arr[mask] = pred[key]
        if not (np.isfinite(arr).all() and (arr[:,0]==0).all()):
            raise ArithmeticError('Nonfinite response or initial drift')
        output[key] = arr
    return output,dict(measured=n,strict=int(valid.sum()),prior=prior.tolist(),
                       posterior_above_half=int((activity>.5).sum()),
                       moved_001=int((abs(base).max(1)>.001).sum()))
