"""Estimate viability at five intermediate wells conditional on measured corner patterns."""
from math import log, pi

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
import torch

from scripts.repeat_viability_corners import (MISSING, OBSERVED, SWAP_OBSERVED, augment,
                                              corners, hidden)
from scripts.repeat_viability_joint import weights


REFITS = ('single', 'scale', 'noise', 'rank', 'constant', 'no_screen', 'uncensored')
CONTROLS = REFITS + ('initial', 'prior', 'average', 'rotated')
MODES = CONTROLS + ('pattern_median',)


def design(x, b, d, h):
    """Two drug orders, each with the same ten measurements and derived predictors."""
    visible = augment(x, d)
    if (b.shape != (len(x), 3, 3) or h.shape != (len(x),) or not np.isfinite(b).all()
            or not np.isin(h, [0., .5, 1.]).all()):
        raise ValueError('Require finite six-single forecasts and valid screen flags')
    first = np.concatenate((b, b.transpose(0, 2, 1)))
    gaps = d-corners(b)
    return np.column_stack((visible, first.reshape(2*len(x), 9),
                            np.concatenate((gaps, gaps[:, SWAP_OBSERVED])), np.tile(h, 2)))


def _patterns(mode):
    # Component order is amplitude-major. The unperturbed corner pattern is first.
    amplitudes = [(.4, .25), (1., .5), (2.5, .25)]
    if mode in ('single', 'noise'):
        amplitudes = [(1., 1.)]
    anomalies = [(-1, .8)] + [(i, .05) for i in range(4)]
    if mode in ('single', 'scale'):
        anomalies = [(-1, 1.)]
    items = [(a, np.where(np.arange(4)==j, 9., 1.), log(p*q))
             for a, p in amplitudes for j, q in anomalies]
    return tuple(torch.tensor(np.asarray(v), dtype=torch.float64) for v in zip(*items))


def _observations(x, b, d, h, mode):
    if mode not in MODES:
        raise ValueError('Unknown mixture specification')
    design(x, b, d, h)
    i, j = np.unravel_index(np.arange(9), (3, 3))
    rank = (i[:, None]-i)**2+(j[:, None]-j)**2
    effect = ((x[:, 0, i, None]-x[:, 0, i][:, None, :])**2
              +(x[:, 1, j, None]-x[:, 1, j][:, None, :])**2)
    if mode == 'rank':
        effect.fill(0.)
    gaps = d-corners(b)
    if mode == 'rotated':
        gaps = gaps[:, ::-1].copy()
    level = np.clip(b.reshape(len(x), 9)/100., 0., 1.)
    middle = 4.*level*(1.-level)
    flag = 2.*h[:, None]-1.
    if mode == 'constant':
        middle.fill(0.)
    if mode in ('constant', 'no_screen'):
        flag.fill(0.)
    return (tuple(torch.tensor(v, dtype=torch.float64) for v in
                  (rank, effect, gaps, middle, flag)), _patterns(mode))


def _components(observations, theta, prior=False):
    """Likelihood, conditional means and marginal variances for all components."""
    (rank, effect, gaps, middle, flag), (amplitude, multiplier, log_prior) = observations
    distance = torch.sqrt(rank/(1.5*theta[0].exp()).square()
                          +effect/(25.*theta[1].exp()).square()+1.e-12)
    scale = torch.exp(theta[4]*middle+theta[5]*flag)
    latent = (8.*theta[2].exp()).square()*scale[:, None, :]*scale[:, :, None]
    latent = latent*(1.+distance)*torch.exp(-distance)
    noise = (5.5*theta[3].exp()*scale).square()
    # Form only the observed block, the cross-covariance and the needed diagonal.
    amp2 = amplitude.square()[None, :, None, None]
    observed = latent[:, OBSERVED][:, :, OBSERVED][:, None]*amp2
    cross = latent[:, MISSING][:, :, OBSERVED][:, None]*amp2
    variance = latent.diagonal(dim1=1, dim2=2)[:, None, MISSING]*amp2[..., 0]
    system = observed+torch.diag_embed(noise[:, None, OBSERVED]*multiplier)
    chol = torch.linalg.cholesky(system)
    rhs = torch.cat((gaps[:, None, :, None].expand(-1, len(amplitude), -1, -1),
                     cross.transpose(-1, -2)), dim=-1)
    solved = torch.cholesky_solve(rhs, chol)
    mean = (cross@solved[..., :1]).squeeze(-1)
    variance = variance+noise[:, None, MISSING]-(cross*solved[..., 1:].transpose(-1, -2)).sum(-1)
    if prior:
        log_weight = log_prior.expand(len(gaps), -1)
    else:
        log_det = chol.diagonal(dim1=-1, dim2=-2).log().sum(-1)
        log_joint = log_prior-log_det-.5*(gaps[:, None, :]*solved[..., 0]).sum(-1)
        log_weight = torch.log_softmax(log_joint, dim=1)
    return log_weight, mean, variance


def posterior(x, b, d, h, theta, mode):
    if np.shape(theta) != (6,) or not np.isfinite(theta).all():
        raise ValueError('Require six finite parameters')
    t = torch.as_tensor(np.zeros(6) if mode=='initial' else theta, dtype=torch.float64)
    log_weight, mean, var = _components(_observations(x, b, d, h, mode), t, mode=='prior')
    if not torch.all(var>0.) or not torch.isfinite(log_weight).all():
        raise ValueError('Invalid conditional distribution')
    return log_weight.exp().numpy(), mean.numpy(), var.numpy()


def median(weights, means, variances):
    """A positive mixture's marginal median lies between its component medians."""
    left, right = means.min(1), means.max(1)
    sd = np.sqrt(variances)
    for _ in range(52):
        mid = .5*(left+right)
        cdf = (weights[:, :, None]*ndtr((mid[:, None]-means)/sd)).sum(1)
        left = np.where(cdf<.5, mid, left)
        right = np.where(cdf>=.5, mid, right)
    return .5*(left+right)


def predict(x, b, d, h, theta, mode='pattern_median'):
    w, mu, variance = posterior(x, b, d, h, theta, mode)
    correction = (w[:, :, None]*mu).sum(1) if mode=='average' else median(w, mu, variance)
    return (hidden(b)+correction).clip(0., np.where(h==0., 100., np.inf)[:, None])


def objective(x, b, y, h, pair, mode):
    """Conditional log density given the four corners, averaged over held positions."""
    if (mode not in REFITS+('pattern_median',) or y.shape != b.shape
            or not np.isfinite(y).all() or len(pair)!=len(y)):
        raise ValueError('Require eligible refit and complete support outcomes')
    observations = _observations(x, b, corners(y), h, mode)
    mass = torch.as_tensor(weights(pair, h), dtype=torch.float64)
    target = torch.tensor(hidden(y-b), dtype=torch.float64)
    censored = torch.as_tensor((hidden(y)==100.) & (h[:, None]==0.) & (mode!='uncensored'))

    def evaluate(parameters):
        theta = torch.tensor(parameters, dtype=torch.float64, requires_grad=True)
        log_weight, mu, var = _components(observations, theta)
        z = (mu-target[:, None])/var.sqrt()
        density = -.5*(log(2.*pi)+var.log()+z.square())
        values = torch.where(censored[:, None], torch.special.log_ndtr(z), density)
        likelihood = torch.logsumexp(log_weight[:, :, None]+values, dim=1)
        loss = .01*theta.square().sum()-mass@likelihood.mean(1)
        loss.backward()
        return loss.item(), theta.grad.detach().numpy().copy()

    return evaluate


def fit(x, b, y, h, pair, mode):
    loss = objective(x, b, y, h, pair, mode)
    start = np.zeros(6)
    result = minimize(loss, start, jac=True, method='L-BFGS-B', bounds=[(-2., 2.)]*6,
                      options=dict(maxiter=150, ftol=1.e-12, gtol=1.e-7))
    gradient = [(loss(result.x+s)[0]-loss(result.x-s)[0])/2.e-5 for s in np.eye(6)*1.e-5]
    discrepancy = np.max(abs(result.jac-gradient))
    if not result.success or not discrepancy < 1.e-6:
        raise ArithmeticError(f'Parameter check failed {result.message}, gradient error {discrepancy}')
    return dict(theta=result.x.tolist(), loss=result.fun, initial=loss(start)[0],
                gradient_error=discrepancy, iterations=result.nit)
