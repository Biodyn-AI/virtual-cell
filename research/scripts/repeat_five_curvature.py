"""One ridge-regularized diagonal curvature step for reference-cell adaptation."""
import torch

from scripts.repeat_five_categorical import Conditional, classify

DIRECT = ('curve_unit','curve_mean','curve_rotated','curve_personal','curve_shared',
          'curve_off','curve_product','curve_all')


def eliminate(a,b,residual,variance):
    """Solve each sign's shared and personal systems without a dense donor block."""
    width = b.shape[2]
    eye = torch.eye(width,dtype=b.dtype,device=b.device)
    # First two axes are participant and sign. Only the Hessian is variance-weighted.
    v = variance.transpose(1,2).unsqueeze(-1)
    left,right = a[:,None],b[:,None]
    rhs = torch.cat([residual.transpose(1,2).unsqueeze(-1),v*left],3)
    transposed = right.transpose(2,3)
    partial = torch.linalg.solve(transposed@(v*right)+eye,transposed@rhs)
    adjusted = (left.transpose(2,3)@(rhs-v*(right@partial))).sum(0)
    common = torch.linalg.solve(adjusted[:,:,1:]+eye,adjusted[:,:,:1])
    private = partial[:,:,:,:1]-partial[:,:,:,1:]@common
    return common[:,:,0].T,private[:,:,:,0].transpose(1,2)


def reference_statistics(model,x,y):
    a,b,u,v,residual,prior = model.design(x,y,2)
    active = model.order<=2
    r = residual[:,:,active]
    _,labels = classify(y,y)
    # Recover the exact conditional sign means of the original network.
    mean = model.basis[:,active][labels]-r
    variance = (1.-mean.square()).clamp_min(0.)
    return a,b,u,v,r,prior[:,:,active],variance


def _fit(a,b,r,variance,mode,permutation,check):
    if mode=='unit':
        variance = torch.ones_like(variance)
    elif mode=='mean':
        variance = variance.mean(1,keepdim=True).expand_as(variance)
    elif mode=='rotated':
        if (permutation is None or permutation.shape!=variance.shape[:2] or permutation.dtype!=torch.long
                or not torch.all(permutation.sort(1).values==torch.arange(128,device=a.device))):
            raise ValueError('Require a within-person permutation for every reference packet')
        variance = variance[torch.arange(len(a),device=a.device)[:,None],permutation]
    elif mode not in ('all','off','personal','shared'):
        raise ValueError('Unknown curvature model')
    if mode in ('personal','off'):
        a = torch.zeros_like(a)
    if mode in ('shared','off'):
        b = torch.zeros_like(b)
    shared,private = eliminate(a,b,r,variance)
    gap = None
    if check:
        # Evaluate both blocks of the original normal equations on the full cohort.
        remaining = r-variance*(a@shared+b@private)
        g1 = (a.transpose(1,2)@remaining).sum(0)-shared
        g2 = b.transpose(1,2)@remaining-private
        gap = max(g1.abs().max().item(),g2.abs().max().item())
    return shared,private,gap


class Curvature(Conditional):
    def forward(self,x,y,limit,mode='all'):
        if limit!=2:
            raise ValueError('Only first and second order terms are trained')
        a,b,u,v,r,prior,var = reference_statistics(self,x,y)
        shared,private,_ = _fit(a,b,r,var,mode,None,False)
        active = self.order<=2
        gain = self.log_gain[active].exp()
        return (prior+(u@shared+v@private)*gain)@self.basis[:,active].T


@torch.no_grad()
def forecast(model,panels,paired,*,mode='all',permutation=None,check=False):
    """Pool the references once, keeping the query sets at their original lengths."""
    if len(panels)!=len(paired) or not len(panels):
        raise ValueError('Require a matching reference packet for each participant')
    parts = [reference_statistics(model,x[None],paired[i:i+1]) for i,x in enumerate(panels)]
    a,b,u,v,r,prior,var = zip(*parts)
    a,b,r,var = map(torch.cat,(a,b,r,var))
    shared,private,gap = _fit(a,b,r,var,mode,permutation,check)
    active = model.order<=2
    gain = model.log_gain[active].exp()
    logits = []
    for i,base in enumerate(prior):
        delta = u[i][0]@shared+v[i][0]@private[i]
        logits.append((base[0]+delta*gain)@model.basis[:,active].T)
    return logits,gap
