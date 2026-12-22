"""Learn a joint protein forecast and the rank variation inside threshold groups."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_five_categorical import Conditional,classify,correct
from scripts.repeat_five_continuous import Extended,continuous
from scripts.repeat_percentile_learning import ranks

DIRECT=('cotrain_raw','cotrain_off','cotrain_shuffle','cotrain_personal',
        'cotrain_shared','cotrain_prior','cotrain_product','cotrain_all')


def components(counts,cut):
    """The 451 features evaluated on a query block with reference-defined cutoffs."""
    high=(counts>cut[:,None]).to(counts.dtype)
    t=1.-high.mean(1,keepdim=True)+high-2.*ranks(counts)[0]
    sign=1.-2.*high
    i,j=torch.triu_indices(6,6,offset=1,device=counts.device)
    pair=t[:,:,i]*sign[:,:,j]+t[:,:,j]*sign[:,:,i]
    return torch.cat([t,pair-pair.mean(1,keepdim=True)],2)


def implied(high,levels):
    """The Euclidean projection onto the box with average rank one half."""
    raw=.5*(1.+high-high.mean(0)-levels)
    lo=-raw.max(0)
    hi=1.-raw.min(0)
    for _ in range(60):
        shift=(lo+hi)*.5
        below=(np.clip(raw+shift,0.,1.).mean(0)<.5)
        lo=np.where(below,shift,lo)
        hi=np.where(below,hi,shift)
    return np.clip(raw+.5*(lo+hi),0.,1.)


class Cotrain(Extended):
    def __init__(self):
        super().__init__()
        self.levels=nn.Sequential(nn.Linear(53,64),nn.GELU(),nn.Linear(64,21))

    def parts(self,x,y,limit):
        if limit!=2 or self.mode not in ('raw','off','all'):
            raise ValueError('Expected paired signs and an explicit level control')
        a,b,u,v,residual,prior=Conditional.design(self,x,y,limit)
        use=self.order<=2
        _,labels=classify(y,y)
        # Reconstruct the reference mean before the adaptation step.
        ref=self.basis[labels][:,:,use]-residual[:,:,use]
        query=(prior@self.basis.T).softmax(-1)@self.basis[:,use]
        def estimate(left,right,terms):
            q=self.levels(torch.cat([left,right,terms],dim=2))
            return q-q.mean(1,keepdim=True)
        measured=continuous(y)
        if self.mode=='all':
            measured=measured-estimate(a,b,ref)
        if self.mode!='off':
            residual=residual.clone()
            residual[:,:,use]+=measured@self.effect
        return (a,b,u,v,residual,prior),estimate(u,v,query)

    def design(self,x,y,limit,permutation=None):
        if permutation is not None:
            raise ValueError('Shuffle measured levels within each side before inference')
        return self.parts(x,y,limit)[0]

    def forward(self,x,y,limit):
        (a,b,u,v,r,prior),levels=self.parts(x,y,limit)
        logits=(prior+correct(a,b,u,v,r)*self.log_gain.exp())@self.basis.T
        return logits,levels
