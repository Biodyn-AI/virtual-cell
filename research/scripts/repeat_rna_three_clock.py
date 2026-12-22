"""Estimate washout curvature from three earlier mature-RNA measurements."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import betaincinv, logsumexp

from repeat_rna_binomial_decay import RATES
from repeat_rna_washout_history import retention

NOMINEE = "delayed/cap160/width0.75/median"


def check_inputs(counts, rate, step):
    counts, rate = np.asarray(counts), np.asarray(rate)
    if (counts.ndim != 3 or counts.shape[1:] != (3, 2) or rate.shape != (len(counts),)
            or len(counts) == 0 or not np.isfinite(counts).all() or (counts < 0).any()
            or (counts % 1 != 0).any() or (counts[..., 0] > counts[..., 1]).any()
            or not np.isfinite(rate).all() or (rate <= 0).any() or not np.isfinite(step) or step <= 0):
        raise ValueError("Invalid aligned three-clock mature counts or rate")


def assay_fit(counts, rate, step, instant=False, *, second_hour=None):
    """Match the two observed interval changes in genes with independent reference rates."""
    check_inputs(counts, rate, step)
    second_hour = 2 * step if second_hour is None else second_hour
    if not np.isfinite(second_hour) or second_hour <= step:
        raise ValueError("Observation hours must increase after washout")
    proportions = (counts[..., 0] + .5) / (counts[..., 1] + 1.)
    observed = np.diff(np.log(proportions), axis=1)

    def residual(log_params):
        scale = np.exp(log_params[0])
        clearance = np.inf if instant else np.exp(log_params[1]) / step
        log_s1 = np.log(retention(step, rate*scale, clearance))
        log_s2 = np.log(retention(second_hour, rate*scale, clearance))
        curves = np.column_stack([log_s1, log_s2-log_s1])
        return np.median(observed-curves, axis=0)

    start = [0.] if instant else [0., 0.]
    lower = [.125] if instant else [.125, .02]
    upper = [8.] if instant else [8., 128.]
    fit = least_squares(residual, start, bounds=(np.log(lower),np.log(upper)),
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    return (float(np.exp(fit.x[0])), np.inf if instant else float(np.exp(fit.x[1])/step),
            fit.fun.tolist(), singular.tolist())


def posterior_forecast(counts, rate, step, scale, clearance, width, cap, nodes=17, late_only=False,
                       *, second_hour=None, target_hour=None):
    """Average over uncertainty in initial labeled fraction and gene-specific decay rate."""
    check_inputs(counts, rate, step)
    if not all(np.isfinite(v) and v > 0 for v in (scale,width,cap)) or nodes < 1:
        raise ValueError("Invalid prior or depth limit")
    second_hour = 2 * step if second_hour is None else second_hour
    target_hour = 4 * step if target_hour is None else target_hour
    if not np.isfinite([second_hour, target_hour]).all() or not step < second_hour < target_hour:
        raise ValueError("Observation and target hours must increase after washout")
    survival = [retention(t, RATES, clearance) for t in (step, second_hour, target_hour)]
    quantiles = (np.arange(nodes)+.5)/nodes
    output = {"mean": np.empty(len(rate)), "median": np.empty(len(rate))}
    for start in range(0,len(rate),16):
        ix = slice(start,min(start+16,len(rate)))
        part = counts[ix]
        positive, total = part[:,0,0,None], part[:,0,1,None]
        # Equiprobable nodes integrate the posterior for A given only the first clock.
        amplitude = betaincinv(positive+.5,total-positive+.5,quantiles)[...,None]
        prior = -.5*(np.log(RATES[None,:]/(scale*rate[ix,None]))/width)**2
        log_weight = np.broadcast_to(prior[:,None,:],(len(part),nodes,len(RATES))).copy()
        for clock in ((2,) if late_only else (1,2)):
            labeled, depth = part[:,clock,:].T
            effective = np.minimum(1.,cap/np.maximum(depth,1))
            p = np.clip(amplitude*survival[clock-1],1e-12,1-1e-12)
            log_weight += (effective*labeled)[:,None,None]*np.log(p)
            log_weight += (effective*(depth-labeled))[:,None,None]*np.log1p(-p)
        weights = np.exp(log_weight-logsumexp(log_weight,axis=(1,2),keepdims=True)).reshape(len(part),-1)
        future = (amplitude*survival[2]).reshape(len(part),-1)
        output["mean"][ix] = np.sum(weights*future,axis=1)
        order = np.argsort(future,axis=1)
        cdf = np.cumsum(np.take_along_axis(weights,order,axis=1),axis=1)
        output["median"][ix] = np.take_along_axis(future,order,axis=1)[np.arange(len(part)),(cdf<.5).sum(axis=1)]
    return output


def kinetic_field(counts, rates, coverage, folds, step, *, second_hour=None, target_hour=None):
    forecasts, profiles = {}, {}
    p = (counts[...,0]+.5)/(counts[...,1]+1)
    raw = {"persistence":p[:,2], "population_persistence":np.full(len(p),np.median(p[:,2])),
           "whole_exponential":p[:,2]**2/p[:,0],"recent_exponential":p[:,2]**3/p[:,1]**2,
           "recent_linear":p[:,2]+2*(p[:,2]-p[:,1]),"reference_only":p[:,2]*np.exp(-2*step*rates)}
    if second_hour is not None or target_hour is not None:
        second_hour = 2 * step if second_hour is None else second_hour
        target_hour = 4 * step if target_hour is None else target_hour
        if not np.isfinite([step, second_hour, target_hour]).all() or not 0 < step < second_hour < target_hour:
            raise ValueError("Observation and target hours must increase after washout")
        ahead = target_hour - second_hour
        recent_steps = ahead / (second_hour - step)
        # Extrapolate slopes in fraction or log-fraction units per elapsed hour.
        # Log-space clipping handles a steep positive slope without overflow.
        log_recent = np.log(p[:, 2])
        raw.update(
            whole_exponential=np.exp(np.minimum(0., log_recent + ahead / second_hour * (log_recent - np.log(p[:, 0])))),
            recent_exponential=np.exp(np.minimum(0., log_recent + recent_steps * (log_recent - np.log(p[:, 1])))),
            recent_linear=p[:, 2] + recent_steps * (p[:, 2] - p[:, 1]),
            reference_only=p[:, 2] * np.exp(-ahead * rates),
        )
    forecasts.update({"early/"+k:np.clip(v,0,1) for k,v in raw.items()})
    for k in np.unique(folds):
        take = folds==k
        reference = (~take)&(coverage==2)&(counts[...,1]>=100).all(axis=1)
        if reference.sum()<20:
            raise ValueError("Insufficient independent references to estimate curvature")
        delayed = assay_fit(counts[reference],rates[reference],step,second_hour=second_hour)
        instant = assay_fit(counts[reference],rates[reference],step,instant=True,second_hour=second_hour)
        for tag,(scale,h,residual,singular) in (("delayed",delayed),("instant",instant),
                                                ("shared_rate",delayed),("omit_middle",delayed)):
            prior = np.full(take.sum(),np.median(rates[reference])) if tag=="shared_rate" else rates[take]
            profiles[f"{k}/{tag}"] = {"reference_genes":int(reference.sum()),"scale":scale,
                "clearance_half_hours": float(np.log(2)/h),"median_log_residuals":residual,"jacobian_singular_values":singular}
            for cap in (40,160,640):
                for width in (.35,.75,1.5):
                    v = posterior_forecast(counts[take],prior,step,scale,h,width,cap,late_only=tag=="omit_middle",
                                           second_hour=second_hour,target_hour=target_hour)
                    for stat,col in v.items():
                        key=f"{tag}/cap{cap}/width{width}/{stat}"
                        forecasts.setdefault(key,np.full(len(p),np.nan))[take] = col
    return forecasts, profiles
