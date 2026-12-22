"""Preserve variation inside each side of the six measured reference cutoffs."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_five_categorical import Conditional, classify
from scripts.repeat_percentile_learning import ranks

DIRECT = ('within_off','within_shuffle','within_single','within_pairs','within_personal',
          'within_shared','within_product','within_all')


def continuous(paired):
    """Six within-side scores followed by 15 centered pair contributions."""
    if (paired.ndim!=3 or paired.shape[1:]!=(128,6) or not paired.is_floating_point()
            or not torch.isfinite(paired).all() or paired.min()<0):
        raise ValueError('Require 128 paired examples with six finite nonnegative counts')
    cut,_ = classify(paired,paired)
    high = (paired>cut[:,None]).to(paired.dtype)
    mid,_ = ranks(paired)
    t = (1.-high).mean(1,keepdim=True)+high-2.*mid
    sign = 1.-2.*high
    i,j = torch.triu_indices(6,6,offset=1,device=paired.device)
    pair = t[:,:,i]*sign[:,:,j]+t[:,:,j]*sign[:,:,i]
    return torch.cat([t,pair-pair.mean(1,keepdim=True)],2)


def shuffle_sides(paired,seed):
    """Reassign continuous values while keeping each cell's exact six-bit label."""
    rng = np.random.default_rng(seed)
    cut,_ = classify(paired,paired)
    shuffled = paired.clone()
    high = (paired>cut[:,None]).cpu().numpy()
    for person in range(len(paired)):
        for marker in range(6):
            for side in (False,True):
                ids = np.flatnonzero(high[person,:,marker]==side)
                shuffled[person,ids,marker] = paired[person,rng.permutation(ids),marker]
    return shuffled


class Extended(Conditional):
    """Add continuous reference terms to the original pairwise score equations."""

    def __init__(self):
        super().__init__()
        self.effect = nn.Parameter(torch.zeros(21,21))
        self.mode = 'all'

    def design(self,x,y,limit,permutation=None):
        if limit!=2 or permutation is not None or self.mode not in ('off','single','pairs','all'):
            raise ValueError('Expected the pair model and an explicit continuous mode')
        a,b,u,v,residual,initial = super().design(x,y,limit)
        if self.mode!='off':
            feature = continuous(y)
            if self.mode=='single':
                delta = feature[:,:,:6]@self.effect[:6]
            elif self.mode=='pairs':
                delta = feature[:,:,6:]@self.effect[6:]
            else:
                delta = feature@self.effect
            # The parent uses integer subset codes, not lexicographic feature order.
            residual[:,:,self.order<=2] += delta
        return a,b,u,v,residual,initial
