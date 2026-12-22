"""Separate changes in simulated RNA amplitude from temporal shape in study 633."""
import numpy as np

from . import systems_pulse as pulse
from .systems_comparison import averages
from .systems_triangulation import LAB, Source, center, prepare

AXIS = np.array([15,20,30,40,60,90,120,180,240,300])
NAMES = ['RR','II','IR_rms','RI_rms','IR_peak','RI_peak']


def amplitude(y,metric):
    if metric=='rms':
        return np.sqrt(np.mean(y**2,axis=-1,keepdims=True))
    if metric=='peak':
        return np.max(abs(y),axis=-1,keepdims=True)
    raise ValueError('Unknown amplitude definition')


def exchange(shape,scale,metric):
    if shape.shape!=scale.shape:
        raise ValueError('Kinetic histories are not paired')
    a,b = amplitude(shape,metric),amplitude(scale,metric)
    for x in (a,b):
        if not np.isfinite(x).all() or np.any(x[:,0]!=0.) or np.any(x[:,1:]<=0.):
            raise ValueError('Rest must be the only zero-amplitude history')
    return shape*(b/np.where(a>0,a,1.))


def components(rr,ir,ri,ii):
    shape = .5*((ir-rr)+(ii-ri))
    scale = .5*((ri-rr)+(ii-ir))
    return dict(shape=shape,amplitude=scale,shape_minus_amplitude=shape-scale)


def paired(totals,counts,draws,seed):
    width = counts.shape[1]
    choices = np.random.default_rng(seed).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1.
    weights[1:1+width] = 1.-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choices),1)
    return averages(totals,counts,weights)


def forecast(training,gains,anchor,query,history,delay,half,technical):
    labs = sorted({LAB[key] for key in training})
    n = len(half)
    if len(labs)!=2 or set(training)!={k for k in LAB if LAB[k] in labs}:
        raise ValueError('Expected two whole programs')
    fit = np.ones(n,bool)
    sources = prepare(training,gains,technical,fit)
    sources['anchor'] = Source(np.array([120]),center(anchor[:,None],fit),
                               np.full((n,1,1),.16**2),np.full(n,.6))
    if not set(np.concatenate([query]+[s.times for s in sources.values()]))<=set(AXIS):
        raise ValueError('Unregistered clock')
    clocks,idx = np.unique(pulse.clock_pairs(delay,half),axis=0,return_inverse=True)
    ids = np.asarray(idx).ravel()
    groups = pulse.classes()

    def estimate(bank):
        parts = {}
        for key,source in sources.items():
            lab = LAB.get(key,'anchor')
            width = .25 if key=='anchor' else 1./sum(LAB.get(k)==lab for k in sources)
            curves = bank[:,:,np.searchsorted(AXIS,source.times)]
            scores = pulse.evidence(source,curves[ids],False)
            parts[lab] = parts.get(lab,0.)+width*scores
        w = pulse.posterior(sum(parts.values()),groups,'response')
        return np.column_stack([pulse.location(bank[ids,:,j],w,'response')
                                for j in np.searchsorted(AXIS,query)])

    r = pulse.simulations(history,AXIS,clocks,'response')
    i = pulse.simulations(history,AXIS,clocks,'recovery')
    curves = dict(RR=estimate(r),II=estimate(i))
    for metric in ('rms','peak'):
        curves['IR_'+metric] = estimate(exchange(i,r,metric))
        curves['RI_'+metric] = estimate(exchange(r,i,metric))
    if list(curves)!=NAMES or not all(np.isfinite(v).all() for v in curves.values()):
        raise ArithmeticError('Incomplete amplitude and timing panels')
    return curves
