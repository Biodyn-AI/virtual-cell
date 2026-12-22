"""Preserve continuous reference variation while updating the binary score repeatedly."""
import torch
from torch import nn

from scripts.repeat_five_continuous import continuous
from scripts.repeat_five_iterative import Iterative

DIRECT=('refine_one','refine_off','refine_shuffle','refine_personal',
        'refine_shared','refine_prior','refine_product','refine_all')


class Refine(Iterative):
    def __init__(self):
        super().__init__()
        self.effect=nn.Parameter(torch.zeros(21,21))
        self.mode='all'

    def initial(self,x,y):
        if self.mode not in ('all','off'):
            raise ValueError('Specify whether the continuous adjustment is enabled')
        shared,personal,prior,observed=super().initial(x,y)
        # Reuse the same continuous term at each update. Only the expectation changes.
        if self.mode=='all':
            observed=observed+continuous(y)@self.effect
        return shared,personal,prior,observed
