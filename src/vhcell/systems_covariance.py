"""Cross-program covariance of RNA changes, with independently learned private curves."""
import numpy as np
from scipy.special import ndtr, softmax

from . import systems_cascade as cascade
from .systems_instrument import frequencies
from .systems_triangulation import center, prepare, programs

GRID = np.array([15,20,30,40,60,90,120,180,240,300])
SCALES = [(a,b,c) for a in (0.,.5,1.,3.,8.) for b,c in
          ((.35,.35),(1.,1.),(3.,3.),(4.,.5),(.5,4.))]
MODES = ('average','raw','unit','smooth','fixed','within','shuffled','anchor','transfer')
NAMES = tuple('cov_'+s for s in ('single','mean','discrete','tight','equal',*MODES))


def positive(x):
    """Euclidean projection onto the symmetric positive semidefinite cone."""
    values,vectors = np.linalg.eigh((x+x.T)*.5)
    return (vectors*np.maximum(0.,values))@vectors.T


def surface(b,slots,target,weight,fixed=False):
    """Fit the clock matrix B A B' from native-time moment estimates."""
    if not weight.any():
        return np.zeros_like(b)
    w = weight/weight.sum()
    x = b[slots]
    if fixed:
        template = x@x.T
        factor = (w*target*template).sum()/((w*template**2).sum()+.01*len(b))
        return max(0.,factor)*(b@b.T)
    design = np.kron(x,x)
    hessian = (design.T*w.ravel())@design+.01*np.eye(b.size)
    rhs = design.T@(w*target).ravel()
    lipschitz = np.linalg.eigvalsh(hessian)[-1]
    momentum = (np.sqrt(lipschitz)-.1)/(np.sqrt(lipschitz)+.1)
    def gradient(a):
        return (hessian@a.ravel()-rhs).reshape(b.shape)
    previous = point = np.zeros_like(b)
    for it in range(5000):
        current = positive(point-gradient(point)/lipschitz)
        if it%10==0 and np.linalg.norm(current-positive(current-gradient(current)))<1.e-10:
            fitted = b@current@b.T
            if np.linalg.eigvalsh(fitted).min() < -1.e-9:
                raise ArithmeticError('Nonpositive fitted time covariance')
            return fitted
        point = current + momentum*(current-previous)
        previous = current
    raise ArithmeticError('Covariance fit failed gradient check')


def moments(y,error,assays,raw=False):
    """Fit-half product matrix corrected for shared measurement noise where applicable."""
    valid = np.isfinite(y)
    z = np.where(valid,y,0.)
    if not raw:
        for j in range(y.shape[1]):
            v = y[valid[:,j],j]
            if len(v):
                limit = max(.1,4*np.median(abs(v-np.median(v)))/.67449)
                z[:,j] = np.clip(z[:,j],-limit,limit)
    reliability = valid*.15**2/(.15**2+np.diagonal(error,axis1=1,axis2=2))
    weighted = z*reliability
    support = reliability.T@reliability
    remove = np.einsum('ni,nij,nj->ij',reliability,error,reliability)
    corrected = weighted.T@weighted-remove
    average = np.divide(corrected,support,out=np.zeros_like(support),where=support>0)
    lengths = np.equal.outer(assays,assays).sum(axis=1)
    return average,support/np.outer(lengths,lengths)


def learn(b,slots,y,error,assays,lab,mode):
    """Only between-investigator products determine C in the main fit."""
    target,w = moments(y,error,assays,mode=='raw')
    same = np.equal.outer(lab,lab)
    shared = surface(b,slots,target,w*(same if mode=='within' else ~same),fixed=mode=='fixed')
    residual = target-shared[np.ix_(slots,slots)]
    private = [surface(b,slots,residual,w*np.logical_and.outer(lab==k,lab==k)) for k in (0,1)]
    if mode=='average':
        private = [np.mean(private,axis=0)]*2
    return shared,*private


def conditional(y,error,slots,query,lab,profiles,scale):
    """Gaussian state on the observed coordinates only. Missing placeholders have unit variance."""
    c,d1,d2 = profiles
    a,b1,b2 = scale
    shared = c*a*a
    v = shared[np.ix_(slots,slots)]
    for k,d in enumerate((b1*b1*d1,b2*b2*d2,.5*(d1+d2))):
        v += np.logical_and.outer(lab==k,lab==k)*d[np.ix_(slots,slots)]
    valid = np.isfinite(y)
    observed = np.where(valid,y,0.)
    sigma = (v+error)*(valid[:,None,:]&valid[:,:,None])
    diag = np.arange(len(slots))
    sigma[:,diag,diag] += ~valid
    link = shared[np.ix_(slots,query)]
    rhs = np.concatenate((observed[:,:,None],link*valid[:,:,None]),axis=2)
    solved = np.linalg.solve(sigma,rhs)
    sign,ld = np.linalg.slogdet(sigma)
    mu = solved[:,:,0]@link
    var = np.diag(shared)[query]-np.einsum('ntq,tq->nq',solved[:,:,1:],link)
    if np.any(sign<=0) or not np.isfinite(var).all() or np.min(var)<-1.e-8:
        raise ArithmeticError('Invalid conditional variance')
    score = -.5*(valid.sum(1)*np.log(2*np.pi)+ld+(observed*solved[:,:,0]).sum(1))
    return score,mu,np.maximum(var,0.)


def continuous(means,variance,probability):
    """Pointwise absolute-error action under a continuous Gaussian mixture."""
    low,high = means.min(axis=1),means.max(axis=1)
    sd = np.sqrt(variance)
    for _ in range(42):
        mid = (low+high)*.5
        below = (ndtr((mid[:,None]-means)/sd)*probability[:,:,None]).sum(1)<.5
        low,high = np.where(below,mid,low),np.where(below,high,mid)
    return (low+high)*.5


def _outputs(y,error,slots,query,lab,profiles,fit,mode):
    scores,means,variance = zip(*(conditional(y,error,slots,query,lab,profiles,s) for s in SCALES))
    likelihood = np.column_stack(scores)
    curves = np.stack(means,axis=1)[~fit]
    var = np.stack(variance,axis=1)[~fit]
    training = fit & np.isfinite(y).any(1)
    unseen = .05**2+.5*np.diag(profiles[1]+profiles[2])[query]
    def probability(values):
        prior = frequencies(values[training])
        return softmax(values[~fit]+np.log(prior),axis=1)
    p = probability(likelihood)
    output = {'cov_'+mode:continuous(curves,var+unseen,p)}
    if mode=='transfer':
        discrete,mean = cascade.mixture(curves,p)
        keep = np.array([a==b for _,a,b in SCALES])
        output.update(cov_single=curves[:,SCALES.index((1.,1.,1.))],cov_mean=mean,
                      cov_discrete=discrete,cov_tight=continuous(curves,var+.005**2,p),
                      cov_equal=continuous(curves[:,keep],var[:,keep]+unseen,
                                           probability(likelihood[:,keep])))
    return output


def _block(sources,fit,mode):
    groups=programs(sources)
    if len(groups)!=2:
        raise ValueError('Two distinct predictor programs required')
    series=[(i,sources[k]) for i,group in enumerate(groups) for k in group]
    slots = _slots(np.concatenate([s.times for i,s in series]))
    lengths = [len(s.times) for _,s in series]
    lab = np.repeat([i for i,s in series],lengths)
    assays = np.repeat(np.arange(len(lengths)),lengths)
    y = np.empty((len(fit),len(slots)))
    error = np.zeros((len(fit),len(slots),len(slots)))
    for i,(_,s) in enumerate(series):
        scale = np.ones(len(fit)) if mode=='unit' else s.gain
        y[:,assays==i] = s.y/scale[:,None]
        error[np.ix_(np.arange(len(fit)),assays==i,assays==i)] = s.covariance/scale[:,None,None]**2
    if mode=='shuffled':
        idx = np.flatnonzero(fit)
        perm = np.random.default_rng(1635).permutation(idx)
        other = lab==1
        y[np.ix_(idx,other)] = y[np.ix_(perm,other)]
        error[np.ix_(idx,other,other)] = error[np.ix_(perm,other,other)]
    return y,error,slots,assays,lab


def _slots(times):
    ids = np.searchsorted(GRID,times)
    if np.any(ids==len(GRID)) or not np.array_equal(GRID[ids],times):
        raise ValueError('Time outside registered schedule')
    return ids


def _root(matrix):
    scaled = matrix/np.diag(matrix).mean()
    d,v = np.linalg.eigh(scaled)
    return (v*np.sqrt(np.maximum(d,0.)))@v.T


def forecast(training,gains,anchor,query,history,delay,half,technical):
    """Predict at unit instrument gain using two training programs. Anchor only in its control."""
    query = _slots(query)
    n = len(half)
    shapes = cascade.shapes(history,GRID,delay,half)
    smooth = cascade.prior(shapes,GRID,'smooth')[0]
    basis = _root(.5*(cascade.prior(shapes,GRID,'base').mean(0)+smooth))
    order = np.random.default_rng(635).permutation(n)
    output = {k:np.full((n,len(query)),np.nan) for k in NAMES}
    for fold in (0,1):
        fit = np.zeros(n,bool)
        fit[order[fold::2]] = True
        sources = prepare(training,gains,technical,fit)
        for mode in MODES:
            y,error,slots,assays,lab = _block(sources,fit,mode)
            root = _root(smooth) if mode=='smooth' else basis
            profiles = learn(root,slots,y[fit],error[fit],assays,lab,mode)
            if mode=='anchor':
                y = np.column_stack([y,center(anchor[:,None],fit)/.6])
                error = np.pad(error,((0,0),(0,1),(0,1)))
                error[:,-1,-1] = (.16/.6)**2
                slots = np.r_[slots,_slots([120])]
                lab = np.r_[lab,2]
            for key,curves in _outputs(y,error,slots,query,lab,profiles,fit,mode).items():
                output[key][~fit] = curves
    if any(not np.isfinite(v).all() for v in output.values()):
        raise ArithmeticError('Incomplete covariance forecast')
    return output
