"""Estimate a joint state distribution at each of seven reference thresholds."""
from copy import deepcopy
import hashlib

import torch
from torch.nn import functional as F
from scripts.repeat_five_continuous import Extended
from scripts.repeat_five_cotrain import components
from scripts.repeat_five_rank import center
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_surface_network import GRID

DIRECT=('sweep_uniform','sweep_median','sweep_initial','sweep_direct')
METHODS=DIRECT+('sweep_fit_uniform','sweep_fit_median','sweep_fit_initial','sweep')


def cutoff(paired,counts,level):
    if (level not in range(1,8) or paired.ndim!=3 or paired.shape[1] not in (96,128)
            or paired.shape[2]!=6 or counts.ndim!=3 or counts.shape[0]!=len(paired) or counts.shape[2]!=6):
        raise ValueError('Require a level between one and seven and 96 or 128 paired examples')
    grid=torch.as_tensor(GRID[:-1],device=paired.device)
    value=paired.kthvalue(paired.shape[1]*level//8,dim=1).values
    cut=grid[(value[:,:,None]-grid).abs().argmin(2)]
    code=((counts>cut[:,None]).long()*(1 << torch.arange(6,device=paired.device))).sum(2)
    return cut,code


class Sweep(Extended):
    """The third argument chooses the threshold. Log interaction order is always two."""

    def design(self,x,y,level,permutation=None):
        if permutation is not None:
            raise ValueError('Permuted labels are not part of this design')
        n=y.shape[1]
        if x.shape[1]<=n or x.shape[2]!=5 or len(x)!=len(y):
            raise ValueError('Expected visible inputs on paired examples and target rows')
        cut,labels = cutoff(y,y,level)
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
        # With one pseudocount on both sides, the mean sign equals sum(signs)/(n+2).
        # Its inverse hyperbolic tangent is half the log odds in this sign convention.
        intercept = torch.atanh(signs.sum(1,keepdim=True)/(n+2.))*(self.order==1)
        mask = self.order<=2
        initial = (self.scale*self.head(h)+intercept)*mask
        a,b = (.25*self.maps(h).tanh()).chunk(2,dim=2)
        expected=(initial[:,:n]@self.basis.T).softmax(-1)@self.basis
        residual=(signs-expected)*mask
        residual[:,:,mask]+=components(y,cut)@self.effect
        return a[:,:n],b[:,:n],a[:,n:],b[:,n:],residual,initial[:,n:]


def adapt(original,x,y,seed,steps=128):
    """Fit on 96/32 splits and leave the input model unchanged."""
    if len(x)<8 or x.shape!=(len(y),128,5) or y.shape[1:]!=(128,6) or steps<1:
        raise ValueError('Expected paired examples only')
    model=deepcopy(original).float().train()
    visible,hidden=x.float(),y.float()
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.00005)
    trace=[]
    for i in range(1,steps+1):
        ids=torch.randperm(len(x),generator=gen)[:8,None]
        order=torch.rand(8,128,generator=gen).argsort(1)
        opt.zero_grad(set_to_none=True)
        level=(i-1)%7+1
        obs=hidden[ids,order]
        logits=model(visible[ids,order],obs[:,:96],level)
        _,code=cutoff(obs[:,:96],obs[:,96:],level)
        logp=logits.log_softmax(2)
        nll=-logp.gather(2,code[:,:,None]).mean()
        brier=(logp.exp()-F.one_hot(code,64)).square().sum(2).mean()
        loss=nll+2.*brier
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stamp=hashlib.sha256(ids.numpy().tobytes()+order.numpy().tobytes()).hexdigest()
        trace.append((stamp,loss.item()))
    return model.state_dict(),trace
