"""Use regularized within-group covariances to recognize paired protein profiles."""
import torch

from scripts.repeat_five_prototypes import Prototypes, profiles
from scripts.repeat_five_transfer_gate import _source

METHODS = ('ellipsoid_source', 'ellipsoid_marker', 'ellipsoid_diagonal', 'ellipsoid_local',
           'ellipsoid_pooled', 'ellipsoid_rotated', 'ellipsoid_first', 'ellipsoid_joint')


def covariance(z, membership, mode):
    """Pool raw moments, including the variation between different people."""
    d = z.size(-1)
    mass = membership.sum(1).unsqueeze(-1)
    outer = (z.unsqueeze(-1)*z.unsqueeze(-2)).flatten(2)
    totals = membership.transpose(1, 2) @ torch.cat((z, outer), -1)
    cohort = totals.sum(0, keepdim=True)/mass.sum(0, keepdim=True)
    if mode == 'pooled':
        moments = cohort.expand_as(totals)
    elif mode == 'local':
        moments = totals/mass
    else:
        moments = (totals+8*cohort)/(mass+8)
    mean = moments[:, :, :d]
    raw = moments[:, :, d:].unflatten(-1, (d, d)) - mean.unsqueeze(-1)*mean.unsqueeze(-2)
    diag = raw.diagonal(dim1=-2, dim2=-1)
    return mean, .5*raw + torch.diag_embed(diag.clamp_min(.03) - .5*diag)


def density(x, mean, cov, check=False):
    """Solve for all query cells with a single factorization per group."""
    delta = (x[:, None]-mean[:, :, None]).transpose(-2, -1)
    factor = torch.linalg.cholesky(cov)
    scaled = torch.linalg.solve_triangular(factor, delta, upper=False)
    logdet = 2*factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    logp = -.5*(scaled.square().sum(-2)+logdet.unsqueeze(-1))
    gap = 0.
    if check:
        values, vectors = torch.linalg.eigh(cov)
        proj = vectors.transpose(-1, -2) @ delta
        direct = -.5*(proj.square()/values.unsqueeze(-1)+values.log().unsqueeze(-1)).sum(-2)
        gap = float((direct-logp).abs().max())
        if values.min() < .015-1.e-10 or gap >= 1.e-9:
            raise ArithmeticError('Unverified covariance calculation')
    return logp.transpose(1, 2), gap


class Ellipsoid(Prototypes):
    def correct(self, logits, coords, membership, labels, mode, check=False):
        if mode == 'diagonal':
            return super().correct(logits, coords, membership, labels, 'joint', check)
        if mode == 'rotated':
            membership = membership.roll(1, dims=1)
        n = labels.size(1)
        mean, cov = covariance(coords[:, :n], membership, mode)
        logp, gap = density(coords[:, n:], mean, cov, check)
        mass = membership.sum(1)[:, None]
        posterior = (self.temperature.sigmoid()*logp+mass.log()).softmax(-1)
        p = profiles(posterior, membership, labels)
        if check:
            weights = (posterior/mass) @ membership.transpose(1, 2)
            direct = weights @ labels.flatten(2)
            gap = max(gap, float((direct-p.flatten(2)).abs().max()),
                      float((posterior.sum(-1)-1).abs().max()), float((p.sum(-1)-1).abs().max()))
        offset = (16*p).clamp_min(1.e-6).log()
        return logits+2*self.influence.sigmoid()*offset, gap

    @torch.no_grad()
    def checked(self, x, y):
        logits, features, labels, gap = _source(self, x, y)
        membership, coords = self.components(features, y)
        forecasts = {}
        for mode in ('joint', 'diagonal', 'local', 'pooled', 'rotated'):
            values, error = self.correct(logits, coords, membership, labels, mode, check=True)
            gap = max(gap, error)
            if not torch.isfinite(values).all() or gap >= 1.e-9:
                raise ArithmeticError('Unverified protein distribution')
            forecasts[mode] = values
        return forecasts, gap
