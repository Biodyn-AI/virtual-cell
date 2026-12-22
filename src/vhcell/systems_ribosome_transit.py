"""Coding-region transit, a shared ribosome budget and age-dependent protein survival."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

MODES = ('transit','no_competition','no_transit','no_crowding','no_age','age_shuffle',
         'unscaled','constant_protein','half_speed','double_speed','recent','linear')
TIMES = np.array([0,180,360,720,1080,1440])


@dataclass(frozen=True)
class Cell:
    length: np.ndarray
    loading: np.ndarray
    rna_half: np.ndarray
    protein_half: np.ndarray
    complex: np.ndarray
    valid: np.ndarray


def transition(cell,dt,mode):
    """Return the homogeneous step and time-averaged occupancy response.

    The first eight pools have repeated rates. A matrix exponential handles
    those rates and any coincidences with the last two decay rates. By
    equilibrium the inlet coefficient is one minus the homogeneous row sum.
    """
    n = len(cell.length)
    speed = {'half_speed':150.,'double_speed':600.}.get(mode,300.)
    velocity = 8.*speed/cell.length
    k = np.log(2.)/cell.protein_half
    if mode=='constant_protein':
        k = np.full(n,np.log(2.)/1440.)
    b = np.log(2.)/120.
    vulnerable = cell.complex
    if mode=='age_shuffle':
        vulnerable = np.random.default_rng(713).permutation(vulnerable)
    q = k+b+(b*vulnerable if mode!='no_age' else 0.)
    # Last row accumulates average occupancy across segments and elapsed time.
    matrix = np.zeros((n,11,11))
    if mode!='no_transit':
        for i in range(8):
            matrix[:,i,i] = -velocity*dt
            if i:
                matrix[:,i,i-1] = velocity*dt
        matrix[:,8,7] = q*dt
        matrix[:,10,:8] = 1./8.
    matrix[:,8,8] = -q*dt
    matrix[:,9,8] = k*dt
    matrix[:,9,9] = -k*dt
    step = expm(matrix)
    if mode=='no_transit':
        step[:,:8] = 0.
    young = k/(k+b)
    return step[:,:10,:10],step[:,10,:8],young


def simulate(cell,mean,weight,steps,mode='transit',*,keep=False):
    """Advance departures from rest. One means basal abundance at each stage."""
    physical = (cell.length,cell.loading,cell.rna_half,cell.protein_half)
    if (mode not in MODES or steps<=0 or steps%8 or not 0<=weight<=1
            or any(x.shape!=mean.shape for x in (*physical,cell.valid,cell.complex))
            or mean.ndim!=1 or cell.complex.dtype!=bool or cell.valid.dtype!=bool
            or not cell.valid.any() or not np.isfinite(physical).all() or np.min(physical)<=0
            or not np.isfinite(mean).all() or mean[~cell.valid].any()):
        raise ValueError('Invalid transport inputs')
    n = len(mean)
    dt = 1440./steps
    operator,average,young = transition(cell,dt,mode)
    inlet = 1.-operator.sum(2)
    occupancy = cell.loading/cell.loading.sum()
    # Coefficients of inherited occupancy and newly initiated ribosomes.
    old = average*occupancy[:,None]
    new = (1.-average.sum(1))*occupancy
    crowding = np.minimum(.80,10.*cell.loading/cell.length)
    if mode=='no_crowding':
        crowding = np.zeros(n)
    lifetime = np.log(2.)/cell.rna_half
    duration = 720. if mode=='recent' else 1440.
    end = -np.expm1(-duration*lifetime)
    amplitude = mean.clip(-5.,5.)
    snapshots = {int(t*steps//1440) for t in TIMES}
    x = np.zeros((n,10))
    saved = [1.+x] if keep else []
    supply = np.empty(steps)
    balance = boundary = 0.
    minimum = 1.
    for i in range(steps):
        t = max(0.,dt*(i+.5)-(1440.-duration))
        progress = t/duration if mode=='linear' else -np.expm1(-t*lifetime)/end
        rna = np.exp2(amplitude*progress)
        drive = rna/(1.+crowding*(rna-1.))
        inherited = np.einsum('ij,ij->',old,x[:,:8])
        # Solve the mean budget for F. B = 1 + inherited + new @ (F*drive-1).
        free = (1. if mode=='no_competition' else
                (.25+.75*(new.sum()-inherited))/(.25+.75*(new@drive)))
        current = free*drive-1.
        supply[i] = free
        x = np.einsum('ijk,ik->ij',operator,x)+inlet*current[:,None]
        minimum = min(minimum,1.+float(x.min()))
        if free<=0 or minimum<=0 or not np.isfinite(free):
            raise ArithmeticError('Nonpositive abundance or free supply')
        residual = .25*(free-1.)+.75*(inherited+new@current)
        gap = .25*(free-1.)+.75*(occupancy@x[:,:8].mean(1))
        balance = max(balance,abs(float(residual)))
        boundary = max(boundary,abs(float(gap)))
        if keep and i+1 in snapshots:
            saved.append(1.+x)
    total = np.log2(1.+young*x[:,8]+(1.-young)*x[:,9])
    factor = 1. if mode=='unscaled' else .5+.5*weight
    protein = np.where(cell.valid,factor*(total-np.median(total[cell.valid])),0.)
    if ((mode!='no_competition' and balance>1.e-9) or not np.isfinite(x).all()
            or not np.isfinite(protein).all() or not np.isfinite(supply).all()):
        raise ArithmeticError('Invalid dynamics')
    return dict(protein=protein,states=np.array(saved),supply=supply,
                balance=balance,boundary=boundary,minimum=minimum)
