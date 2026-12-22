"""Estimate gene-specific effective clearance from three mature-RNA count measurements."""

import numpy as np
from scipy.special import betaincinv, logsumexp

from repeat_rna_binomial_decay import RATES
from repeat_rna_three_clock import check_inputs
from repeat_rna_washout_history import retention


def predict(counts, rate, step, scale, clearance, width, *, quadrature=9, nodes=17,
            cap=160, rate_width=.75, omit_middle=False):
    """Integrate a shared clearance prior against each gene's own early measurements."""
    check_inputs(counts, rate, step)
    if (not all(np.isfinite(v) and v > 0 for v in (scale, clearance, cap, rate_width))
            or not np.isfinite(width) or width < 0 or nodes < 1 or quadrature < 1):
        raise ValueError("Invalid clearance prior, molecule cap or integration order")
    # A point prior collapses exactly onto the prior shared-clearance forecast.
    z, mass = np.polynomial.hermite.hermgauss(quadrature if width else 1)
    rates_h = clearance*np.exp(np.sqrt(2.)*width*z)
    survival = [np.stack([retention(t*step, RATES, h) for h in rates_h]) for t in (1,2,4)]
    amp_nodes = (np.arange(nodes)+.5)/nodes
    output = {stat:np.empty(len(rate)) for stat in ("mean","median")}
    for i, row in enumerate(counts):
        positive, n = row[0]
        amp = betaincinv(positive+.5,n-positive+.5,amp_nodes)[:,None,None]
        prior_k = -.5*(np.log(RATES/(scale*rate[i]))/rate_width)**2
        log_weight = np.broadcast_to(np.log(mass)[None,:,None]+prior_k[None,None,:],
                                     (nodes,len(mass),len(RATES))).copy()
        for clock in ((2,) if omit_middle else (1,2)):
            positive, n = row[clock]
            p = np.clip(amp*survival[clock-1],1e-12,1-1e-12)
            weight = min(1.,cap/max(1,n))
            log_weight += weight*(positive*np.log(p)+(n-positive)*np.log1p(-p))
        posterior = np.exp(log_weight.ravel()-logsumexp(log_weight))
        future = (amp*survival[2]).ravel()
        output["mean"][i] = np.dot(posterior,future)
        order = np.argsort(future)
        output["median"][i] = future[order[np.searchsorted(np.cumsum(posterior[order]),.5)]]
    return output


def continuous_median(response, density):
    """Integrate across each monotone segment to avoid placing its mass at an endpoint."""
    if (response.ndim != 2 or response.shape != density.shape or response.shape[0] == 0
            or response.shape[1] < 2 or not np.isfinite(response).all()
            or np.any(np.diff(response, axis=1) < 0)
            or np.any(density < 0) or not np.isfinite(density).all()):
        raise ValueError("Invalid continuous posterior grid")
    # All rows share a uniform source grid. Its constant spacing cancels when finding half the mass.
    cumulative = np.column_stack([np.zeros(len(response)),
                                  np.cumsum((density[:,1:]+density[:,:-1])/2,axis=1)])
    half = .5*cumulative[:,-1].sum()
    if half <= 0:
        raise ValueError("Empty continuous posterior")
    row_id = np.arange(len(response))
    low, high = float(response[:,0].min()), float(response[:,-1].max())
    while high-low > 1e-9:
        mid = (high+low)/2
        left = np.zeros(len(response),dtype=int)
        right = np.full(len(response),response.shape[1]-1,dtype=int)
        while np.any(right-left > 1):
            center = (left+right)//2
            go_right = response[row_id,center] <= mid
            left = np.where(go_right,center,left)
            right = np.where(go_right,right,center)
        start = response[row_id,left]
        span = response[row_id,right]-start
        progress = np.clip(np.divide(mid-start,span,out=np.zeros_like(start),where=span>0),0.,1.)
        w0,w1 = density[row_id,left],density[row_id,right]
        inside = cumulative[row_id,left] + progress*(w0 + .5*progress*(w1-w0))
        mass = np.where(mid>=response[:,-1],cumulative[:,-1],
                        np.where(mid<response[:,0],0.,inside)).sum()
        if mass >= half:
            high = mid
        else:
            low = mid
    return (high+low)/2


def continuous_forecast(counts, rate, step, scale, clearance, width, *, grid_size=129, nodes=17):
    """Integrate the same continuous clearance prior on a uniform log-rate scale."""
    check_inputs(counts,rate,step)
    if grid_size < 3 or nodes < 1 or not all(np.isfinite(v) and v>0 for v in (scale,clearance,width)):
        raise ValueError("Invalid continuous clearance prior")
    # Descending z orders the predicted retained fraction from low to high.
    z = np.linspace(8.,-8.,grid_size)
    clear = clearance*np.exp(width*z)
    survival = [np.column_stack([retention(t*step,RATES,h) for h in clear]) for t in (1,2,4)]
    q = (np.arange(nodes)+.5)/nodes
    out = {k:np.empty(len(rate)) for k in ("mean","median","edge_mass")}
    for i, row in enumerate(counts):
        pos,n = row[0]
        amp = betaincinv(pos+.5,n-pos+.5,q)[:,None,None]
        prior_k = -.5*(np.log(RATES/(scale*rate[i]))/.75)**2
        density = np.broadcast_to(prior_k[None,:,None]-.5*z[None,None,:]**2,
                                  (nodes,len(RATES),len(z))).copy()
        for clock in (1,2):
            pos,n = row[clock]
            p = np.clip(amp*survival[clock-1],1e-12,1-1e-12)
            density += min(1.,160/max(1,n))*(pos*np.log(p)+(n-pos)*np.log1p(-p))
        density = np.exp(density-density.max()).reshape(-1,len(z))
        response = (amp*survival[2]).reshape(-1,len(z))
        mass = np.sum((density[:,1:]+density[:,:-1])/2)
        moment = density*response
        out["mean"][i] = np.sum((moment[:,1:]+moment[:,:-1])/2)/mass
        out["median"][i] = continuous_median(response,density)
        out["edge_mass"][i] = .5*(density[:,0]+density[:,1]+density[:,-2]+density[:,-1]).sum()/mass
    return out
