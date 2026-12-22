"""An empirical Bayes model with separate kinetic, size and recurrence priors."""
import numpy as np
from scipy.special import ndtr

from . import systems_pulse as pulse
from .systems_refractory import AXIS, amplitude
from .systems_triangulation import LAB, Source, center, prepare, programs

A = np.array([0.,.04,.12,.36,1.08,3.24])


def transitions():
    """Distribution of a recurrent laboratory's amplitude given nominal amplitude."""
    matrix = np.eye(len(A))*.7
    for j in range(len(A)):
        matrix[j,max(j-1,0)] += .15
        matrix[j,min(j+1,len(A)-1)] += .15
    matrix[0] = np.eye(len(A))[0]
    return matrix


def prior(evidence):
    mass = np.ones(evidence.shape[1])
    for _ in range(40):
        weights = mass*evidence
        mass = 1.+(weights/weights.sum(1,keepdims=True)).sum(0)
    return mass/mass.sum()


def private(scores):
    by_amplitude = scores.mean(1)
    return by_amplitude@prior(by_amplitude)


def posterior(inputs,matrix,recurrence,uniform=False,no_private=False):
    """Integrate recurrence per donor before normalizing the shared posterior."""
    r = np.asarray(recurrence)
    base = [x[:,0,0] if no_private else private(x) for x in inputs]
    local = [x@matrix.T for x in inputs]
    joint = []
    for rate in r:
        product = np.ones_like(local[0])
        for donor,marginal in zip(local,base,strict=True):
            product *= rate*donor+(1.-rate)*marginal[:,None,None]
        joint.append(product)
    evidence = np.stack([x.mean(1) for x in joint],axis=1)
    weights = np.ones(evidence.shape[1:]) if uniform else prior(
        evidence.reshape(len(evidence),-1)).reshape(evidence.shape[1:])
    # All shapes give the same resting prediction. Store private mass in a single cell.
    future = np.zeros_like(inputs[0])
    inactive = np.zeros(len(future))
    for rate,part,weight in zip(r,joint,weights,strict=True):
        prob = part*weight
        future += rate*prob
        inactive += (1-rate)*prob.sum((1,2))
    future = future@matrix
    future[:,0,0] += inactive
    return future/future.sum((1,2),keepdims=True)


def library(history,clocks,mode):
    curves = pulse.simulations(history,AXIS,clocks,mode)[:,1:65]
    return curves/(.36 if mode=='unnormalized' else amplitude(curves,'rms'))


def likelihood(blocks,curves,idx,gaussian=False,temper=1.):
    """Use one covariance for all amplitudes, expanding each quadratic in the scale."""
    if curves.shape[-1]!=len(AXIS) or any(not set(s.times)<=set(AXIS) for s in blocks):
        raise ValueError('Expected the complete registered kinetic axis')
    scores = np.zeros((len(idx),curves.shape[1],len(A)))
    for source in blocks:
        x = curves[:,:,np.searchsorted(AXIS,source.times)][idx]
        y = source.y/source.gain[:,None]
        valid = np.isfinite(y)
        y = np.where(valid,y,0.)
        x *= valid[:,None,:]
        m = y.shape[1]
        cov = source.covariance/source.gain[:,None,None]**2+.04**2*(1.+np.eye(m))
        cov *= valid[:,:,None]&valid[:,None,:]
        j = np.arange(m)
        cov[:,j,j] += ~valid
        precision = np.linalg.inv(cov)
        y_precision = np.einsum('bi,bij->bj',y,precision)
        square = np.sum(y_precision*y,axis=1)
        cross = np.sum(y_precision[:,None,:]*x,axis=-1)
        signal = np.sum((x@precision)*x,axis=-1)
        q = square[:,None,None]-2*cross[:,:,None]*A+signal[:,:,None]*A**2
        if q.min() < -1.e-7:
            raise ArithmeticError('Negative residual energy')
        q = np.maximum(0.,q)
        scores -= .5*(q if gaussian else (5+valid.sum(1))[:,None,None]*np.log1p(q/5))
    scores -= scores.max((1,2),keepdims=True)
    # Preserve a finite tail when the two sources give mutually exclusive large effects.
    return np.exp(np.maximum(-300.,scores*(temper/len(blocks))))


def forecast_curves(bank,idx,query,weights,sd):
    out = np.empty((len(idx),len(query)))
    for j,k in enumerate(np.searchsorted(AXIS,query)):
        y = bank[idx,:,k,None]*A
        if sd==0.:
            out[:,j] = (y*weights).sum((1,2))
            continue
        lo,hi = y.min((1,2)),y.max((1,2))
        for _ in range(30):
            mid = .5*(lo+hi)
            cdf = (weights*ndtr((mid[:,None,None]-y)/sd)).sum((1,2))
            lo = np.where(cdf<.5,mid,lo)
            hi = np.where(cdf<.5,hi,mid)
        out[:,j] = .5*(lo+hi)
    return out


def forecast(training,gains,anchor,query,history,delay,half,technical):
    labs = {LAB[k] for k in training}
    if (len(labs)!=2 or set(training)!={k for k in LAB if LAB[k] in labs}
            or not set(np.concatenate([query]+[s[1] for s in training.values()]))<=set(AXIS)):
        raise ValueError('Unregistered source or clock')
    n = len(half)
    fit = np.ones(n,bool)
    blocks = prepare(training,gains,technical,fit)
    paired = [[blocks[k] for k in keys] for keys in programs(training)]
    aux = Source(np.array([120]),center(anchor[:,None],fit),np.full((n,1,1),.16**2),np.full(n,.6))
    clocks,idx = np.unique(pulse.clock_pairs(delay,half),axis=0,return_inverse=True)
    idx = np.ravel(idx)
    base = library(history,clocks,'response')
    inputs = [likelihood(s,base,idx) for s in paired]
    variation = transitions()
    rates = [0.,.6,1.]
    p = posterior(inputs,variation,rates)
    y = forecast_curves(base,idx,query,p,.15)
    out = dict(recurrent=y,mean=forecast_curves(base,idx,query,p,0.),
               scaled_half=.5*y,scaled_three_quarters=.75*y)
    for name in ('shared','fixed','rigid','uniform','no_private','immediate','unnormalized',
                 'common','step','broad','anchor','gaussian'):
        bank,rows,parts = base,idx,inputs
        if name in ('immediate','unnormalized','common','step'):
            if name=='common':
                rows = np.zeros(n,int)
                bank = library(history,[[16.,240.]],'response')
            else:
                bank = library(history,clocks,'recovery' if name=='immediate' else name)
            parts = [likelihood(s,bank,rows) for s in paired]
        elif name=='gaussian':
            parts = [likelihood(s,base,idx,True) for s in paired]
        elif name=='anchor':
            parts = [*inputs,likelihood([aux],base,idx,temper=.25)]
        trans = np.eye(len(A)) if name in ('fixed','rigid') else variation
        recurrent = [1.] if name in ('shared','rigid') else rates
        w = posterior(parts,trans,recurrent,name=='uniform',name=='no_private')
        out[name] = forecast_curves(bank,rows,query,w,.30 if name=='broad' else .15)
    if len(out)!=16 or any(x.shape!=(n,len(query)) or not np.isfinite(x).all() for x in out.values()):
        raise ArithmeticError('Incomplete amplitude forecasts')
    return {'amp_'+k:v for k,v in out.items()}
