"""Integrate protein age and ribosome transit over uncertain turnover and RNA timing."""
import numpy as np
from scipy.special import gammainc, hyp1f1

from .systems_ribosome_transit import transition


def step(speed,rate,t):
    """CDF for eight equal exponential stages at speed followed by one at rate."""
    v,r = speed[:,None],rate[:,None]
    x = v*t
    out = gammainc(8,x)
    fast = (speed>1.2*rate)
    # P(Gamma(8,v) <= t) minus the fraction still waiting in the last stage.
    f = v[fast]-r[fast]
    out[fast] -= (v[fast]/f)**8*np.exp(-r[fast]*t)*gammainc(8,f*t)
    # A finite integral form avoids division by zero at nearly coincident rates.
    if (~fast).any():
        z = x[~fast]
        out[~fast] -= (np.exp(-z)*z**8/40320.)*hyp1f1(1,9,(v[~fast]-r[~fast])*t)
    return out


def standardize(raw):
    log = np.log2(raw)
    return np.clip(log-np.nanmedian(log),-2.5,2.5)


def clock_nodes(native,sites,covered,*,native_only=False):
    """Condition a shared turnover deviation on the available independent sources."""
    if sites.shape!=(len(native),4):
        raise ValueError('Expected Dalian, Munich, Madrid and Dundee')
    sources = [(native,.65)]
    if not native_only:
        sources.extend((column,.9) for column in sites[:,:3].T)
    numerator = np.zeros(len(native))
    precision = np.full(len(native),1./.6**2)
    for raw,sd in sources:
        available = np.isfinite(raw)
        if available.any():
            precision[available] += 1./sd**2
            numerator[available] += standardize(raw)[available]/sd**2
    mean = numerator/precision
    center = np.median(mean[covered])
    location = np.log2(1440.)+np.where(covered,mean-center,0.)
    return location,np.where(covered,1./np.sqrt(precision),0.)


def matched_order(native,complexes,covered):
    rng = np.random.default_rng(724)
    order = np.arange(len(covered))
    for own in (False,True):
        for part in (False,True):
            ids = np.flatnonzero(covered&(native==own)&(complexes==part))
            order[ids] = rng.permutation(ids)
    return order


def drive(cell,mean,duration,steps,crowding):
    """Solve the 713 mean ribosome budget once per onset and crowding regime."""
    dt = 1440./steps
    operator,average,_ = transition(cell,dt,'transit')
    motion = operator[:,:8,:8].copy()
    inlet = 1.-motion.sum(2)
    occupancy = cell.loading/cell.loading.sum()
    old = average*occupancy[:,None]
    new = (1.-average.sum(1))*occupancy
    limit = np.minimum(.80,10.*cell.loading/cell.length) if crowding else 0.
    k = np.log(2.)/cell.rna_half
    end = -np.expm1(-duration*k)
    amplitude = mean.clip(-5.,5.)
    x = np.zeros((len(mean),8))
    initiations = np.empty((len(mean),steps))
    supply = np.empty(steps)
    for i in range(steps):
        elapsed = max(0.,dt*(i+.5)-(1440.-duration))
        rna = np.exp2(amplitude*(-np.expm1(-elapsed*k)/end))
        response = rna/(1.+limit*(rna-1.))
        inherited = np.einsum('ij,ij->',old,x)
        free = (.25+.75*(new.sum()-inherited))/(.25+.75*(new@response))
        current = free*response-1.
        x = np.einsum('ijk,ik->ij',motion,x)+inlet*current[:,None]
        if free<=0 or abs(.25*(free-1.)+.75*(inherited+new@current))>1.e-9:
            raise ArithmeticError('Unbalanced ribosome pool')
        initiations[:,steps-i-1] = current
        supply[i] = free
    return initiations,supply


def readout(cell,inlet,half):
    """Convolve the piecewise-constant drive in reverse time, from newest to oldest."""
    t = np.linspace(0.,1440.,inlet.shape[1]+1)
    response = np.ones(len(half))
    for start in range(0,len(half),512):
        sl = slice(start,start+512)
        v = 2400./cell.length[sl]
        k = np.log(2.)/half[sl]
        q = k+np.log(2.)/60.
        cdf = step(v,k,t)
        # Young fraction k/(k+b). Combining the young and mature responses
        # cancels the fast component outside complexes. It halves inside them.
        mask = cell.complex[sl]
        if mask.any():
            fraction = .5*k[mask]/(k[mask]+np.log(2.)/120.)
            cdf[mask] += fraction[:,None]*(step(v[mask],q[mask],t)-cdf[mask])
        response[sl] += np.einsum('ij,ij->i',np.diff(cdf,axis=1),inlet[sl])
    if not np.isfinite(response).all() or response.min()<=0:
        raise ArithmeticError('Nonpositive protein fold')
    return response


def posterior(cell,inlet,location,sd):
    delta = np.sqrt(3.)*sd
    center = readout(cell,inlet,np.exp2(location))
    return (4.*center+readout(cell,inlet,np.exp2(location+delta))
            +readout(cell,inlet,np.exp2(location-delta)))/6.


def assay(fold,valid,weight):
    values = np.log2(fold)
    return np.where(valid,(.5+.5*weight)*(values-np.median(values[valid])),0.)
