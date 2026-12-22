"""Half-hour movement evidence conditioned on a four-step latent countdown."""
import math
import numpy as np
import torch
from torch import nn

ARMS=['static','unordered','no_history','no_lineage','aligned']
SEEDS=[34201,34202,34203]
NAMES=['stage_'+k for k in ARMS]+['phase_'+k for k in ARMS[:-1]]+[
        'phase_unshrunk','phase_anchor','countdown']


def steps(seq,mask,x):
    """The baseline finishes before the first of four recent half-hour steps."""
    n=len(x)
    if (seq.shape!=(n,17,4) or mask.shape!=(n,17) or mask.dtype!=bool
            or not mask[:,:5].all() or (mask[:,1:]&~mask[:,:-1]).any()
            or np.min(x[:,1])<2 or not np.isfinite(seq).all()):
        raise ValueError('Continuous two-hour history required')
    trajectory=np.asarray(seq,dtype=float)
    delta=trajectory[:,:-1]-trajectory[:,1:]
    speed=np.hypot(delta[:,:,2],delta[:,:,3])
    z=np.empty((n,4,17),dtype=np.float32)
    z[:,:,:2]=trajectory[:,:4,:2]
    z[:,:,2:4]=delta[:,:4,:2]
    z[:,:,4]=speed[:,:4]
    z[:,:,5]=x[:,1,None]-.5*np.arange(4)
    z[:,:,6]=x[:,2,None]
    z[:,:,7]=np.divide(z[:,:,5],x[:,4,None],out=np.zeros((n,4)),
                      where=(x[:,3,None]==1)&(x[:,4,None]>0))
    older=mask[:,4:]
    for k,values in enumerate([trajectory[:,:,0],trajectory[:,:,1],speed]):
        # A speed is defined only when both positions exist. Speed step i
        # ends at i and starts at i+1, in reverse-chronological coordinates.
        present=mask[:,5:] if k==2 else older
        count=present.sum(1,keepdims=True)
        old=values[:,4:]
        mean=np.where(present,old,0.).sum(1,keepdims=True)/count.clip(1)
        dev=np.where(present,old-mean,0.)
        std=np.sqrt((dev*dev).sum(1,keepdims=True)/count.clip(1))
        diff=np.where(count>0,values[:,:4]-mean,0.)
        z[:,:,8+k]=diff
        z[:,:,11+k]=diff/std.clip(.05)
    z[:,:,14]=trajectory[:,:4,0]-np.where(older,trajectory[:,4:,0],-np.inf).max(1,keepdims=True)
    z[:,:,15]=trajectory[:,:4,1]-np.where(older,trajectory[:,4:,1],np.inf).min(1,keepdims=True)
    z[:,:,16]=older.sum(1,keepdims=True)/13
    return z


def normalize(arr,n):
    """In-place pilot population scaling, pooling step positions for the sequence."""
    x=arr.reshape(-1,arr.shape[-1])
    train=arr[:n].reshape(-1,arr.shape[-1])
    if not np.shares_memory(x,arr):
        raise ValueError('Inputs must be contiguous')
    center=train.mean(0,dtype=np.float64)
    ss=np.zeros(len(center))
    for k in range(0,len(train),16384):
        part=train[k:k+16384]-center
        ss+=np.einsum('ij,ij->j',part,part)
    scale=np.sqrt(ss/len(train)).clip(1.e-6)
    for k in range(0,len(x),16384):
        part=x[k:k+16384]
        part[:]=np.clip((part-center)/scale,-5.,5.)
        if not np.isfinite(part).all():
            raise ValueError('Nonfinite coordinate')


def align(e,unordered):
    """Return one correction per future split bin, nearest first."""
    if unordered:
        # Average over all time permutations. Each stage sees every step equally.
        return e.mean(1).flip(1).cumsum(1).flip(1)
    return torch.stack([e.diagonal(q,1,2).sum(1) for q in range(4)],1)


def features(x,z,arm):
    if arm not in ARMS or x.shape[1] not in (105,125):
        raise ValueError('Unrecognized control or feature matrix')
    def copy(a):
        return a.clone() if torch.is_tensor(a) else a.copy()
    if arm=='no_history':
        z=copy(z)
        z[:,:,8:]=0.
    if arm=='no_lineage':
        x,z=copy(x),copy(z)
        x[:,:7]=0.
        if x.shape[1]==125:
            x[:,37:40]=0.
            x[:,67:69]=0.
        else:
            x[:,29]=0.
        z[:,:,5:8]=0.
    return x,z


def predict(x,z,y,arm,seed,*,updates=None):
    """One local pilot fit. Only rows with training labels can be sampled."""
    n=len(y)
    if not 0<n<len(x) or z.shape!=(len(x),4,17) or y.min()<0 or y.max()>5:
        raise ValueError('Misaligned or empty pilot')
    if updates is None:
        updates=min(4096,max(128,math.ceil(4*n/1024)))
    torch.manual_seed(seed)
    prior=np.bincount(y,minlength=6)+1.
    context=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Dropout(.1),
                          nn.Linear(64,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,6))
    stage=nn.Sequential(nn.Linear(17,16),nn.SiLU(),nn.Dropout(.1),nn.Linear(16,4))
    with torch.no_grad():
        context[-1].weight.zero_()
        context[-1].bias.copy_(torch.tensor(np.log(prior/prior.sum())))
        stage[-1].weight.zero_()
        stage[-1].bias.zero_()
    params=list(context.parameters())+list(stage.parameters())
    opt=torch.optim.AdamW(params,lr=.003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,updates,eta_min=.00015)
    batches=torch.Generator().manual_seed(seed+1000)
    static,seq,labels=map(torch.from_numpy,[x,z,y])

    def logits(indices):
        a,b=features(static[indices],seq[indices],arm)
        out=context(a)
        # Compute both branches even in the static model to match dropout draws.
        linked=align(stage(b),arm=='unordered')
        if arm!='static':
            out[:,1:5]=out[:,1:5]+linked
        return out

    estimates=np.zeros(len(x)-n)
    for j in range(1,updates+1):
        ids=torch.randint(n,(1024,),generator=batches)
        opt.zero_grad(set_to_none=True)
        cost=nn.functional.cross_entropy(logits(ids),labels[ids])
        cost.backward()
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if j in (3*updates//4,updates):
            context.eval()
            stage.eval()
            with torch.inference_mode():
                for offset in range(n,len(x),4096):
                    end=offset+4096
                    probs=logits(slice(offset,end)).softmax(1)
                    estimates[offset-n:end-n]+=.5*probs.double()[:,1:5].sum(1).numpy()
            context.train()
            stage.train()
    return estimates


def combined(bank,timing,depth,count,rate):
    if bank.shape!=(len(ARMS),len(SEEDS),len(timing)) or len(depth)!=len(timing):
        raise ValueError('Incomplete network or prior forecasts')
    average=bank.mean(1)
    anchor=.5*(timing+depth)
    blend=.5*(anchor+average)
    def shrink(q):
        return (count*q+16*rate)/(count+16)
    p=np.column_stack([*average,*shrink(blend[:-1]),blend[-1],shrink(anchor),shrink(blend[-1])])
    if not ((0.<=p)&(p<=1.)).all():
        raise ValueError('Invalid risks')
    return p
