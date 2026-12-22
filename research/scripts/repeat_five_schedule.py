"""Select the duration of a reconciled rank forecast without using query labels."""
import numpy as np
import torch

from scripts.repeat_five_horizon import minimum
from scripts.repeat_five_ordinal import bins,balance
from scripts.repeat_five_reconcile import reconcile
from scripts.repeat_five_rerank import forward as ordinal
from scripts.repeat_five_retune import forward as threshold
from scripts.repeat_pattern_target import BITS
from scripts.repeat_percentile_projection import project

DIRECT=('schedule_equal','schedule_best','schedule_shuffled','schedule_direct')
METHODS=DIRECT+('schedule_fit_equal','schedule_fit_best','schedule_fit_shuffled','schedule')


def labels(held):
    """Match the midrank scale of 768 cells while validating on just 32."""
    if held.ndim!=3 or held.shape[1:]!=(32,6) or not torch.isfinite(held).all():
        raise ValueError('Require 32 reference outcomes per participant')
    mid=bins(held)[1].numpy()
    return .5+(mid-.5)*(767*32/(768*31))


def errors(x,truth):
    if (truth.ndim!=3 or truth.shape[1:]!=(32,6) or not len(truth)
            or x.shape!=(6,*truth.shape) or not np.isfinite(x).all() or not np.isfinite(truth).all()):
        raise ValueError('Require predictions and ranks for the same held rows')
    rows=[]
    for y in (truth,np.roll(truth,1,1)):
        residual=(x-y).reshape(6,-1)
        gram=residual@residual.T/truth.size
        check=(x*x-2*x*y+y*y).mean((1,2,3))
        if abs(gram.diagonal()-check).max()>1.e-12:
            raise ArithmeticError('Validation scores do not replay')
        rows.append(gram)
    return np.stack(rows)


def choose(gram):
    # Scaling the objective by ten lets us reuse the simplex solver with its
    # fixed 0.0001 penalty, equivalent to 0.00001 on the original loss.
    weights,gap=minimum(10.*gram)
    gradient=gram@weights+.00001*weights
    if np.max(abs(weights*(gradient-weights@gradient)))>1.e-11:
        raise ArithmeticError('Complementarity check failed')
    return weights,gap/10.


@torch.no_grad()
def estimate(rank_models,threshold_models,x,support,held):
    """Scoring outcomes are absent from this interface."""
    if (x.ndim!=3 or x.shape[1:]!=(128,5) or support.shape!=(len(x),96,6)
            or len(rank_models)!=2 or len(threshold_models)!=2 or len(held)==0
            or len(np.unique(held))!=len(held) or min(held)<0 or max(held)>=len(x)):
        raise ValueError('Expected paired models and an omitted group with 96 support rows')

    def average(models,fn):
        a,b=(fn(net,x,support)[held] for net in models)
        return (a+b)*.5

    density=balance(average(rank_models,ordinal)).numpy()
    mass=average(threshold_models,threshold).softmax(-1).numpy()@BITS
    values=[]
    checks={}
    for p,q in zip(density,mass,strict=True):
        rank,info=reconcile(p,q)
        values.append(project(rank))
        for key,v in info.items():checks[key]=max(checks.get(key,0),v)
    return np.stack(values),checks
