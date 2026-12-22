"""Re-estimate reference residuals after moving the conditional protein distribution."""
import torch
from torch import nn

from scripts.repeat_five_categorical import Conditional,classify,solve
from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks

DIRECT=('iterative_one','iterative_two','iterative_fixed','iterative_personal',
        'iterative_shared','iterative_prior','iterative_product','iterative_all')


class Iterative(Conditional):
    def __init__(self):
        super().__init__()
        self.damping=nn.Parameter(torch.zeros(2,21))

    def initial(self,x,y):
        """Preserve the 427 features while exposing the initial reference coefficients."""
        if x.shape[1]<=128 or x.shape[2]!=5 or len(x)!=len(y):
            raise ValueError('Require 128 paired examples and at least one query per person')
        cut,labels = classify(y,y)
        signs = self.basis[labels]
        summary = torch.cat([cut.to(x.dtype).log1p()/4,signs[:,:,self.order<=2].mean(1)],1)
        mid,tie = ranks(x)
        log = x.log1p()
        mean = log.mean(1,keepdim=True)
        sd = log.std(1,keepdim=True).clamp_min(.15)
        shifted = log-mean
        fraction = (x>0).to(x.dtype).mean(1,keepdim=True)
        h = self.start(torch.cat((log/4,shifted,shifted/sd,center(shifted,2),mid*2-1,tie,
                                  mean.expand_as(x)/4,sd.expand_as(x),fraction.expand_as(x),
                                  summary[:,None].expand(-1,x.size(1),-1)),2))
        h = h+self.blocks[0](h)
        h = h+self.pool(torch.cat([h.mean(1,keepdim=True),h.std(1,keepdim=True)],2))
        for layer in self.blocks[1:]:
            h = h+layer(h)
        h = self.norm(h)
        # With one pseudocount on both sides, the mean sign equals sum(signs)/130.
        # Its inverse hyperbolic tangent is half the log odds in this sign convention.
        intercept = torch.atanh(signs.sum(1,keepdim=True)/130.)*(self.order==1)
        mask = self.order<=2
        initial = (self.scale*self.head(h)+intercept)*mask
        a,b = (.25*self.maps(h).tanh()).chunk(2,dim=2)
        return a,b,initial[:,:,mask],signs[:,:,mask]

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
            expected=(current@basis.T).softmax(-1)@basis
            working=change+gain*(signs-expected)
            first,second=solve(a,b,working,shared,local)
            rate=1. if k==0 else self.damping[k-1].sigmoid()
            common=common+rate*(first-common)
            private=private+rate*(second-private)
            history.append((common,private))
        return common,private,history

    def forward(self,x,y,steps=3):
        a,b,prior,signs=self.initial(x,y)
        common,private,_=self.update(a[:,:128],b[:,:128],prior[:,:128],signs,steps,True,True,False)
        return (prior[:,128:]+a[:,128:]@common+b[:,128:]@private)@self.basis[:,self.order<=2].T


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
        residual=signs.flatten(0,1)-logits.softmax(1)@basis
        rhs=design.T@(shift+residual*model.log_gain[use].exp())
        fit=torch.linalg.solve(system,rhs)
        alpha=1. if not i else model.damping[i-1].sigmoid()
        theta=(1.-alpha)*theta+alpha*fit
        maximum=max(maximum,(theta-torch.cat([common,private.flatten(0,1)])).abs().max().item())
    return maximum


@torch.no_grad()
def forecast(model,panels,paired,*,steps=3,shared=True,local=True,fixed=False,check=False):
    """Fit on all measured rows together without padding the different query lengths."""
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
