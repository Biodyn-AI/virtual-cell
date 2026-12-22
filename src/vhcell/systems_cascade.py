"""Learn shared EGF effects from a mixture of linearized RNA processing models."""
import numpy as np
from scipy.special import softmax

GRID = np.array([15,30,40,60,90,120,180,240,300])


def kinetics(history,times,delay,half,step=1.):
    """Synthesize seven precursor-mediated and two bypass responses from unit forcing."""
    history = np.asarray(history,float)
    ticks = np.rint(times/step).astype(int)
    if (history.ndim!=2 or history.shape[1]!=3 or history[0,0]!=0 or history[-1,0]<300
            or np.any(np.diff(history[:,0])<=0) or not np.isfinite(history).all()
            or np.any(delay<=0) or delay.shape!=half.shape or np.any(half<=0)
            or not np.isfinite([delay,half]).all() or step<=0 or np.any(ticks<0)
            or not np.allclose(ticks*step,times)):
        raise ValueError('Invalid kinetic drivers or clocks')
    when,indices = np.unique(ticks,return_inverse=True)
    clocks = history[:,0]
    cap = np.maximum(1e-12,history[clocks<=300,1:].max(0))
    midpoints = (np.arange(when[-1])+.5)*step
    signals = np.stack([np.interp(midpoints,clocks,v) for v in history[:,1:].T],axis=1)
    signals = np.maximum(0.,signals)/cap
    processing = -np.expm1(-step/delay[:,None])
    decay = -np.expm1(-step*np.log(2)/half[:,None])
    fast = -np.expm1(-step*np.log(2)/np.minimum(half[:,None],20.))
    smooth = np.zeros((2,2))
    rate = -np.expm1(-step/np.array([[30.,60.]]))
    p = np.zeros((len(half),7))
    m = np.zeros((len(half),9))
    stocks = np.zeros((len(half),len(when),9))
    requested = dict(zip(when,range(len(when))))
    for j,u in enumerate(signals,1):
        increment = (u[:,None]-smooth)*rate
        low = smooth+increment/2
        smooth += increment
        drive = np.r_[np.stack([u,u-low[:,0],low[:,1]],axis=1).ravel(),1.]
        change = (drive-p)*processing
        m[:,:7] += (p+.5*change-m[:,:7])*decay
        p += change
        m[:,7:] += (u-m[:,7:])*fast
        if j in requested:
            stocks[:,requested[j]] = m
    return stocks[:,indices]


def shapes(history,times,delay,half,step=1.):
    responses = kinetics(history,np.r_[GRID,times],delay,half,step)
    rms = np.sqrt(np.mean(responses[:,:len(GRID)]**2,axis=1,keepdims=True))
    return responses[:,len(GRID):]/np.maximum(1e-6,rms)


def prior(x,times,mode):
    t = np.log1p(times/20.)
    z = np.sqrt(3)*np.abs(np.subtract.outer(t,t))/.8
    amplitude = np.sqrt(-np.expm1(-times/40.))
    smooth = np.multiply.outer(amplitude,amplitude)*(1.+z)*np.exp(-z)
    if mode=='smooth':
        return np.broadcast_to(smooth,(len(x),len(t),len(t)))
    synthesis = x[:,:,:7]@x[:,:,:7].transpose(0,2,1)/7
    if mode=='synthesis':
        return synthesis
    bypass = x[:,:,7:]@x[:,:,7:].transpose(0,2,1)/2
    return .8*(.6*synthesis+.4*bypass)+.2*smooth


def conditional(y,error,kernel,experiment,scale,share):
    """Condition a single Gaussian component on the observed source entries only."""
    n,m = y.shape
    valid = np.isfinite(y)
    same = np.equal.outer(experiment,experiment)
    cov = error+scale**2*kernel[:,:m,:m]*(share+(1.-share)*same)
    # A missing entry contributes a dummy unit Gaussian, whose determinant and
    # zero quadratic term vanish. Exclude its dimension in the normalizer.
    cov *= valid[:,:,None]&valid[:,None,:]
    j = np.arange(m)
    cov[:,j,j] += ~valid
    sign,logdet = np.linalg.slogdet(cov)
    if not np.all(sign==1):
        raise ArithmeticError('Nonpositive covariance')
    observed = np.where(valid,y,0.)
    solved = np.linalg.solve(cov,observed[:,:,None])
    score = -.5*(valid.sum(1)*np.log(2*np.pi)+logdet+np.sum(observed*solved[:,:,0],axis=1))
    mean = scale**2*share*(kernel[:,m:,:m]@solved)[:,:,0]
    return score,mean


def fit_weights(log_likelihood):
    """Fit the prior frequency for each gene using the other half of the genes."""
    order = np.random.default_rng(621).permutation(len(log_likelihood))
    weights = np.empty_like(log_likelihood)
    for j in (0,1):
        train = log_likelihood[order[j::2]]
        logp = np.zeros(train.shape[1])
        for _ in range(40):
            mass = 1.+softmax(train+logp,axis=1).sum(axis=0)
            logp = np.log(mass/mass.sum())
        weights[order[1-j::2]] = np.exp(logp)
    return weights


def mixture(pred,weights):
    order = np.argsort(pred,axis=1)
    mass = np.take_along_axis(weights[:,:,None],order,axis=1)
    where = (np.cumsum(mass,axis=1)>=.5).argmax(axis=1,keepdims=True)
    chosen = np.take_along_axis(order,where,axis=1)
    median = np.take_along_axis(pred,chosen,axis=1)[:,0]
    return median,np.sum(weights[:,:,None]*pred,axis=1)


def estimate(y,error,kernel,experiment,shares=(0.,.55,.95)):
    scales = [(0.,0.)]+[(s,f) for s in (.08,.25,.75,2.) for f in shares]
    scores,means = zip(*(conditional(y,error,kernel,experiment,s,f) for s,f in scales))
    likelihood = np.column_stack(scores)
    return mixture(np.stack(means,axis=1),softmax(likelihood+np.log(fit_weights(likelihood)),axis=1))
