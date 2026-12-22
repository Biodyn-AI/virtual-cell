"""Cross-coordinate transfer of reference errors in a pairwise conditional model."""
import torch
from torch import nn

from scripts.repeat_five_categorical import Conditional,correct,solve

DIRECT=('response_diagonal','response_linear','response_constant','response_personal',
        'response_shared','response_off','response_product','response_all')


class Response(Conditional):
    def __init__(self):
        super().__init__()
        self.mixing=nn.Parameter(torch.eye(21))
        self.signal=nn.Linear(21,64,bias=False)
        self.context=nn.Linear(21,64)
        self.out=nn.Linear(64,21,bias=False)
        nn.init.zeros_(self.out.weight)

    def adjust(self,prior,z,mode):
        if mode=='diagonal':
            return prior+z*self.mixing.diagonal()
        direct=prior+z@self.mixing
        if mode=='linear':
            return direct
        if mode not in ('all','constant','shared','personal','off'):
            raise ValueError('Unknown feedback control')
        baseline=self.context.bias if mode=='constant' else self.context(prior)
        # Subtraction keeps the correction exactly zero in the absence of a signal.
        return direct+self.out((self.signal(z)+baseline).tanh()-baseline.tanh())

    def forward(self,x,y,limit):
        if limit!=2:
            raise ValueError('Requires first and second order terms')
        a,b,u,v,r,prior=self.design(x,y,limit)
        use=self.order<=2
        z=correct(a,b,u,v,r[:,:,use])*self.log_gain[use].exp()
        return self.adjust(prior[:,:,use],z,'all')@self.basis[:,use].T


@torch.no_grad()
def forecast(model,panels,paired,*,mode='all',check=False):
    """Reuse the cohort solve across all query cells, with no padding."""
    if len(panels)!=len(paired) or not len(panels):
        raise ValueError('Require a paired packet per participant')
    parts=[model.design(x[None],paired[i:i+1],2) for i,x in enumerate(panels)]
    a,b,u,v,r,prior=zip(*parts)
    use=model.order<=2
    a,b,r=torch.cat(a),torch.cat(b),torch.cat(r)[:,:,use]
    if mode in ('personal','off'):
        a=torch.zeros_like(a)
    if mode in ('shared','off'):
        b=torch.zeros_like(b)
    common,private=solve(a,b,r,True,True)
    gap=None
    if check:
        design=torch.cat([a.flatten(0,1),torch.block_diag(*b)],dim=1)
        eye=torch.eye(design.shape[1],dtype=design.dtype,device=design.device)
        direct=torch.linalg.solve(design.T@design+eye,design.T@r.flatten(0,1))
        gap=(torch.cat([common,private.flatten(0,1)])-direct).abs().max().item()
    logits=[]
    for i,base in enumerate(prior):
        delta=u[i][0]@common+v[i][0]@private[i]
        coefs=model.adjust(base[0,:,use],delta*model.log_gain[use].exp(),mode)
        logits.append(coefs@model.basis[:,use].T)
    return logits,gap
