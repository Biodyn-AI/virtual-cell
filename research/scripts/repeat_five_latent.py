"""Marginalize three binary factors and retain their higher-order log contributions."""
import itertools
import math

import torch
from torch import nn

from scripts.repeat_five_categorical import solve
from scripts.repeat_five_iterative import Iterative

DIRECT=('latent_off','latent_mean','latent_rotated','latent_personal',
        'latent_shared','latent_prior','latent_product','latent_all')


class Latent(Iterative):
    def __init__(self):
        super().__init__()
        self.bias_map=nn.Linear(32,3)
        self.loading=nn.Parameter(torch.randn(3,6)*.25)

    def effect(self,bias):
        """The log cosh sum integrates the factors without forming a category by state cube."""
        shift=self.basis[:,self.order==1]@self.loading.T
        field=bias.unsqueeze(-2)+shift
        potential=(torch.logaddexp(field,-field)-math.log(2.)).sum(-1)
        high=self.basis[:,self.order>2]
        return (potential@high/64.)@high.T

    @staticmethod
    def control(bias,mode):
        if mode=='mean':
            return bias[:,:128].mean(1,keepdim=True).expand_as(bias)
        if mode=='rotated':
            return torch.cat([block.roll(1,1) for block in (bias[:,:128],bias[:,128:])],1)
        if mode!='full':
            raise ValueError('Unknown factor control')
        return bias

    def prepare(self,x,y,mode,check=False):
        a,b,prior,signs=self.initial(x,y)
        logits=prior@self.basis[:,self.order<=2].T
        if mode!='off':
            bias=self.control(self.bias_map(4.*torch.cat((a,b),2)),mode)
            extra=self.effect(bias)
            if check:
                torch.testing.assert_close(extra,enumerate_hidden(self,bias),rtol=0.,atol=2.e-11)
            logits=logits+extra
        return a,b,logits,signs

    def correct(self,a,b,initial,signs,steps,shared,local):
        # The latent contribution remains in the logits through every residual update.
        mask=self.order<=2
        basis=self.basis[:,mask]
        gain=self.log_gain[mask].exp()
        common=a.new_zeros(a.shape[-1],21)
        private=b.new_zeros(len(b),b.shape[-1],21)
        history=[]
        for k in range(steps):
            change=a@common+b@private
            expected=(initial+change@basis.T).softmax(-1)@basis
            first,second=solve(a,b,change+gain*(signs-expected),shared,local)
            rate=1. if k==0 else self.damping[k-1].sigmoid()
            common=common+rate*(first-common)
            private=private+rate*(second-private)
            history.append((common,private))
        return common,private,history

    def forward(self,x,y,mode='full'):
        a,b,prior,signs=self.prepare(x,y,mode)
        common,private,_=self.correct(a[:,:128],b[:,:128],prior[:,:128],signs,3,True,True)
        return prior[:,128:]+(a[:,128:]@common+b[:,128:]@private)@self.basis[:,self.order<=2].T


def enumerate_hidden(model,bias):
    """Check all eight hidden states and subtract the constant and low orders explicitly."""
    h=bias.new_tensor(list(itertools.product([-1.,1.],repeat=3)))
    signs=model.basis[:,model.order==1]
    scores=(bias@h.T).unsqueeze(-2)+signs@(h@model.loading).T
    marginal=scores.logsumexp(-1)
    low=model.basis[:,model.order<=2]
    return marginal-marginal.mean(-1,keepdim=True)-(marginal@low/64.)@low.T


def replay(model,a,b,initial,signs,history,shared,local):
    """Check all steps against an independently updated joint ridge system."""
    design=torch.cat([a.flatten(0,1)*shared,torch.block_diag(*b)*local],1)
    system=design.T@design+torch.eye(design.shape[1],dtype=design.dtype)
    theta=design.new_zeros(design.shape[1],21)
    use=model.order<=2
    basis=model.basis[:,use]
    maximum=0.
    for i,(common,private) in enumerate(history):
        shift=design@theta
        logits=initial.flatten(0,1)+shift@basis.T
        residual=signs.flatten(0,1)-logits.softmax(1)@basis
        rhs=design.T@(shift+residual*model.log_gain[use].exp())
        fit=torch.linalg.solve(system,rhs)
        alpha=1. if not i else model.damping[i-1].sigmoid()
        theta=(1.-alpha)*theta+alpha*fit
        maximum=max(maximum,(theta-torch.cat([common,private.flatten(0,1)])).abs().max().item())
    return maximum


@torch.no_grad()
def forecast(model,panels,paired,*,steps=3,shared=True,local=True,mode='full',check=False):
    """Fit on all measured rows together without padding the different query lengths."""
    parts=[model.prepare(x[None],y[None],mode,check) for x,y in zip(panels,paired,strict=True)]
    reference=tuple(torch.cat([v[:,:128] for v in group]) for group in zip(*parts))
    common,private,history=model.correct(*reference,steps,shared,local)
    gap=replay(model,*reference,history,shared,local) if check else None
    basis=model.basis[:,model.order<=2]
    predictions=[]
    for i,(a,b,prior,_) in enumerate(parts):
        logits=prior[0,128:]+(a[0,128:]@common+b[0,128:]@private[i])@basis.T
        predictions.append(logits)
    return predictions,gap
