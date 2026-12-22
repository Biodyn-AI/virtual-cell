"""930. Learn a distribution on non-detection and the positive CD4 rank intervals."""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, logsumexp, softmax
import torch
from torch import nn

from scripts import systems_cd4_hurdle as earlier
from scripts.systems_cd4_hurdle import shared, sources, inputs, check, project


PLAN = 'e9b86ce067729739c26da41a1b264675309845659322e32ff153599b4321a6ec'
SEEDS = (5930,6930,7930)
STEPS = 4000
MODES = ('unadjusted','laboratory','positive','unaugmented','displaced','full')
RAW = ['distribution930/'+str(k) for k in (*SEEDS,*MODES)]


def bins(count):
    """Split each positive tie uniformly over its empirical probability interval."""
    ordered = count.sort(1).values
    positive = count>0
    total = positive.sum(1,keepdim=True)
    zeros = count.size(1)-total
    lo = torch.searchsorted(ordered,count.contiguous())-zeros
    hi = torch.searchsorted(ordered,count.contiguous(),right=True)-zeros
    # Compute integer overlaps after multiplying all endpoints by 12 * total.
    edge = torch.arange(13,device=count.device)*total[:,:,None]
    length = torch.minimum(12*hi[:,:,None],edge[:,:,1:])-torch.maximum(12*lo[:,:,None],edge[:,:,:-1])
    fraction = length.clamp_min(0).to(count.dtype)/(12*(hi-lo))[:,:,None]
    return torch.cat([(~positive)[:,:,None],fraction],2)


def parts(prob):
    """For each category, give a draw from the pooled distribution half credit at ties."""
    mean = prob.mean(1,keepdim=True)
    rank = (prob*(mean.cumsum(2)-.5*mean)).sum(2)
    positive = prob[:,:,1:].sum(2)
    order = rank-.5-.5*(positive-positive.mean(1,keepdim=True))
    return torch.stack([rank,positive,order],2)


def update(x,q,t):
    """Shared and specimen-specific ridge regressions for all 13 outcomes at once."""
    width = x.size(2)
    eye = torch.eye(width,device=x.device,dtype=x.dtype)
    gram = x.mT@x
    transform = torch.linalg.solve(gram+8*eye,torch.cat([gram,x.mT@t],2))
    constraint,offset = transform.split([width,t.size(2)],2)
    common = torch.linalg.solve(2*eye+8*constraint.sum(0),8*offset.sum(0))
    return q@(common+offset-constraint@common)


class Distribution(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.basis = nn.Linear(48,24)
        self.head = nn.Sequential(nn.Linear(48+3*13,64),nn.SiLU(),nn.Linear(64,13))

    def forward(self,z,ref):
        hidden = self.encode(z)
        n = ref.size(1)
        basis = self.basis(hidden).tanh()
        basis = basis-basis[:,:n].mean(1,keepdim=True)
        distribution = bins(ref)
        mean = distribution.mean(1,keepdim=True)
        delta = update(basis[:,:n],basis[:,n:],distribution-mean)
        return self.head(torch.cat([hidden[:,n:],4*delta,mean.expand_as(delta),
                                    mean.mean(0).expand_as(delta)],2))


def objective(logits,y):
    ranks = shared.ranks(y[:,:,None])[:,:,0]
    logp = logits.log_softmax(2)
    mse = (parts(logp.exp())[:,:,0]-ranks).square().mean()
    return torch.stack([mse,-.02*(bins(y)*logp).sum(2).mean()])


def fit(bank,seed,augment):
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng([930,seed])
    torch.manual_seed(seed)
    model = Distribution()
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
    trace = []
    for _ in range(STEPS):
        x,y = sources.draw(rng,bank)
        fraction = 1.
        if augment and noise.random()<.5:
            fraction = 10.**noise.uniform(-1.,0.)
            y = noise.binomial(y.astype(np.int64),fraction).astype(np.float32)
        z = earlier.features(torch.from_numpy(x))
        cd4 = torch.from_numpy(y)
        opt.zero_grad(set_to_none=True)
        loss = objective(model(z,cd4[:,:128]),cd4[:,128:])
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        trace.append([*loss.detach().tolist(),fraction])
    return model.eval(),np.asarray(trace)


def adjust(values,target):
    """Offset all positive logits equally. Exact all-positive is a separate control."""
    odds = logsumexp(values[:,1:],axis=1)-values[:,0]
    shift = 0.
    if target==1.:
        p = np.ones(len(values))
    else:
        if target is not None:
            check(0.<target<1.,'Invalid reference rate')
            low,high = -40.-odds.max(),40.-odds.min()
            for _ in range(64):
                shift = .5*(low+high)
                if expit(odds+shift).mean()<target:
                    low = shift
                else:
                    high = shift
        p = expit(odds+shift)
    probs = np.column_stack([1.-p,p[:,None]*softmax(values[:,1:],axis=1)])
    return parts(torch.from_numpy(probs[None]))[0].numpy(),shift


@torch.no_grad()
def infer(model,example,augment):
    z,y,ends = example
    values = model(z,y).double().numpy()
    if augment:
        wrong = model(z,y.roll(1,1)).double().numpy()
    counts = (y.numpy()>0).sum(1)
    lab = (counts.sum()+.5)/(y.numel()+1)
    personal = (counts+32.*counts.sum()/y.numel()+.5)/(y.size(1)+33.)
    shifts,blocks = [],[]
    for i,n in enumerate(np.diff(np.r_[0,ends])):
        v = values[i,:n]
        choices = [(v,personal[i])]
        if augment:
            choices = [(v,None),(v,lab),(v,1.),(wrong[i,:n],personal[i]),*choices]
        terms,offsets = zip(*(adjust(a,b) for a,b in choices),strict=True)
        blocks.append(np.stack(terms,1))
        shifts.append(offsets)
    return np.vstack(blocks),np.asarray(shifts),np.column_stack([counts,personal,np.full(len(y),lab)])


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_marginal_plan.md',PLAN)
    return earlier.program(root)


def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    bank = sources.load()
    held = {s:earlier.evaluation(s) for s in inputs.SITES}
    predictions,shifts = ({s:[] for s in held} for _ in range(2))
    counts,files = {},{}
    started = time.monotonic()
    for seed in SEEDS:
        for augment in (True,False):
            model,trace = fit(bank,seed,augment)
            path = root/f'weights{seed}_{int(augment)}.npz'
            with path.open('xb') as f:
                np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
            files[path.name] = inputs.sha(path)
            replay = Distribution().eval()
            with np.load(path) as f:
                replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
            for site,example in held.items():
                values,offsets,counts[site] = infer(replay,example,augment)
                predictions[site].append(values)
                shifts[site].append(offsets)
            print(seed,augment,round(time.monotonic()-started,2),flush=True)
    def stack(items):
        # Insert each separately trained control between the positive and displaced modes.
        return np.stack([np.concatenate([a,b],1)[:,[0,1,2,5,3,4]] for a,b in
                         zip(items[::2],items[1::2],strict=True)])
    for site,items in predictions.items():
        individual = stack(items)
        terms = individual.mean(0)
        pred = np.column_stack([individual[:,:,-1,0].T,terms[:,:,0]])
        ends = held[site][2]
        check(pred.shape==(ends[-1],len(RAW)) and np.isfinite(individual).all(),'Invalid predictions')
        for i,person in enumerate(np.split(pred,ends[:-1])):
            np.testing.assert_allclose(person,project(person),rtol=0.,atol=2.e-11)
            section = terms[np.r_[0,ends][i]:ends[i],-1,1]
            np.testing.assert_allclose(section.mean(),counts[site][i,1],rtol=0.,atol=2.e-12)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,individual=individual,terms=terms,ends=ends,names=RAW,
                     shifts=stack(shifts[site]),rates=counts[site])
        files[path.name] = inputs.sha(path)
    check(lock==program(root),'Changed program')
    record = dict(study=930,plan=PLAN,lock=lock,bank=sources.PIN,test=inputs.SITES,files=files,
                  seeds=SEEDS,steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(inputs.write(root/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
