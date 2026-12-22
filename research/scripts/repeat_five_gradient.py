"""Adjust reference errors using the covariance implied by each cell's forecast."""
from copy import copy
import torch
from torch import nn
from scripts.repeat_five_categorical import solve
from scripts.repeat_five_refine import Refine

DIRECT=('gradient_off','gradient_diagonal','gradient_first','gradient_personal',
        'gradient_shared','gradient_prior','gradient_product','gradient_all')


def correction(probability,basis,residual):
    """Multiply by the covariance of 21 moments without materializing it."""
    projection=residual@basis.T
    centered=projection-(probability*projection).sum(-1,keepdim=True)
    return (probability*centered)@basis


class Gradient(Refine):
    def __init__(self):
        super().__init__()
        self.adjust=nn.Parameter(torch.zeros(3,21))
        self.variant='all'

    def update(self,a,b,initial,signs,steps,shared,local,fixed):
        if steps not in (0,1,2,3):
            raise ValueError('Use zero through three updates')
        use=self.order<=2
        basis=self.basis[:,use]
        gain=self.log_gain[use].exp()
        common=a.new_zeros(a.shape[-1],21)
        private=b.new_zeros(len(b),b.shape[-1],21)
        history=[]
        for k in range(steps):
            change=a@common+b@private
            current=initial if fixed else initial+change
            p=(current@basis.T).softmax(-1)
            mean=p@basis
            residual=signs-mean
            if self.variant!='off' and (self.variant!='first' or k==0):
                if self.variant=='diagonal':
                    scaled=(1.-mean.square())*residual
                else:
                    scaled=correction(p,basis,residual)
                residual=residual+self.adjust[k].tanh()*(scaled-residual)
            working=change+gain*residual
            first,second=solve(a,b,working,shared,local)
            rate=1. if k==0 else self.damping[k-1].sigmoid()
            common=common+rate*(first-common)
            private=private+rate*(second-private)
            history.append((common,private))
        return common,private,history

def replay(model,a,b,initial,signs,history,shared,local,fixed):
    """Check all steps against an independently updated joint ridge system."""
    design=torch.cat([a.flatten(0,1)*shared,torch.block_diag(*b)*local],1)
    system=design.T@design+torch.eye(design.shape[1],dtype=design.dtype)
    theta=design.new_zeros(design.shape[1],21)
    use=model.order<=2
    basis=model.basis[:,use]
    maximum=0.
    for i,(common,private) in enumerate(history):
        shift=design@theta
        logits=initial.flatten(0,1)@basis.T
        if not fixed:
            logits+=shift@basis.T
        p=logits.softmax(1)
        mu=p@basis
        residual=signs.flatten(0,1)-mu
        if model.variant!='off' and (model.variant!='first' or i==0):
            # For verification compute the full weighted cross-product directly.
            matrix=basis.T@(p[:,:,None]*basis)
            matrix-=mu[:,:,None]*mu[:,None,:]
            if model.variant=='diagonal':
                matrix=torch.diag_embed(matrix.diagonal(dim1=1,dim2=2))
            adjusted=(matrix@residual[:,:,None]).squeeze(2)
            residual+=model.adjust[i].tanh()*(adjusted-residual)
        rhs=design.T@(shift+residual*model.log_gain[use].exp())
        fit=torch.linalg.solve(system,rhs)
        alpha=1. if not i else model.damping[i-1].sigmoid()
        theta=(1.-alpha)*theta+alpha*fit
        maximum=max(maximum,(theta-torch.cat([common,private.flatten(0,1)])).abs().max().item())
    return maximum


@torch.no_grad()
def forecast(model,panels,paired,*,variant="all",steps=3,shared=True,local=True,fixed=False,check=False):
    """Fit on all measured rows together without padding the different query lengths."""
    if variant not in ('all','off','diagonal','first'):
        raise ValueError('Unknown covariance control')
    model=copy(model)
    model.variant=variant
    parts=[model.initial(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference=tuple(torch.cat([v[:,:128] for v in group]) for group in zip(*parts))
    common,private,history=model.update(*reference,steps,shared,local,fixed)
    gap=replay(model,*reference,history,shared,local,fixed) if check else None
    basis=model.basis[:,model.order<=2]
    predictions=[]
    for i,(a,b,prior,_) in enumerate(parts):
        logits=prior[0,128:]+a[0,128:]@common+b[0,128:]@private[i]
        predictions.append(logits@basis.T)
    return predictions,gap
