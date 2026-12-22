"""926. Estimate CD4 ranks by combining non-detection and conditional comparisons."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import systems_cd4_shared as shared
from scripts.systems_cd4_shared import inputs,check,sources,project


PLAN = '708bf1c6deeaa55a8caca3352e0760de0a525fced489fbda0d360e62d4d47e21'
STEPS = 3000
SEEDS = (5926,6926)
RAW = ['ordinal926/'+k for k in ('5926','6926','direct','positive','constant','displaced','full')]


def features(x):
    logs = x.log1p()
    return torch.cat([shared.features(x),logs-logs[:,:,1:5].mean(2,keepdim=True)],2)


def statistics(y):
    """The rank among positives subtracts the number of zeros from both rank bounds."""
    present = (y>0).float()
    total = present.sum(1,keepdim=True)
    mid = shared.ranks(y.unsqueeze(2)).squeeze(2)
    positive = (mid*y.size(1)-(y.size(1)-total))/total.clamp_min(1)-.5
    return torch.stack([present,mid,present*positive],2)


def solve(z,t):
    n = t.size(1)
    centered = z-z[:,:n].mean(1,keepdim=True)
    x,q = centered[:,:n],centered[:,n:]
    mean = t.mean(1,keepdim=True)
    gram = x.mT@x
    rhs = x.mT@(t-mean)
    penalty = 2*torch.eye(x.size(-1),dtype=z.dtype,device=z.device)
    common = torch.linalg.solve(gram.sum(0)+penalty,rhs.sum(0))
    local = torch.linalg.solve(gram+penalty,rhs)
    return torch.cat([q@common+mean,q@local+mean,mean.expand(-1,q.size(1),-1)],2)


class Ordinal(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.basis = nn.Linear(48,24)
        self.head = nn.Sequential(nn.Linear(57,48),nn.SiLU(),nn.Linear(48,3))

    def forward(self,z,y):
        h = self.encode(z)
        context = solve(self.basis(h).tanh(),statistics(y))
        return self.head(torch.cat([h[:,y.size(1):],context],2))


def win(p,m,s):
    spread = s.square()
    contrast = (m[:,:,None]-m[:,None,:])/torch.sqrt(spread[:,:,None]+spread[:,None,:])
    positive = torch.special.ndtr(contrast)
    overall = .5+.5*(p[:,:,None]-p[:,None,:])+p[:,:,None]*p[:,None,:]*(positive-.5)
    return overall,positive


def params(output):
    return output[:,:,0].sigmoid(),output[:,:,1],F.softplus(output[:,:,2])+.05


def loss(output,target,direct):
    ranks = shared.ranks(target.unsqueeze(2)).squeeze(2)
    if direct:
        pred = output[:,:,0]
        mse = (pred-pred.mean(1,keepdim=True)+.5-ranks).square().mean()
        return torch.stack([mse,mse*0,mse*0])
    overall,prob = win(*params(output))
    mse = (overall.mean(2)-ranks).square().mean()
    seen = target>0
    detection = F.binary_cross_entropy_with_logits(output[:,:,0],seen.float())
    both = seen.unsqueeze(2)&seen.unsqueeze(1)
    both = both & ~torch.eye(target.size(1),device=target.device,dtype=torch.bool)
    comparison = .5+.5*(target[:,:,None]-target[:,None,:]).sign()
    auxiliary = F.binary_cross_entropy(prob.clamp(1.e-6,1-1.e-6),comparison,reduction='none')
    return torch.stack([mse,.02*detection,.02*(auxiliary*both).sum()/both.sum().clamp_min(1)])


def fit(bank,seed,direct):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Ordinal()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00012)
    trace = []
    for _ in range(STEPS):
        x,y = sources.draw(rng,bank)
        z = features(torch.from_numpy(x[:,:192]))
        cd4 = torch.from_numpy(y)
        optimizer.zero_grad(set_to_none=True)
        objective = loss(model(z,cd4[:,:128]),cd4[:,128:192],direct)
        objective.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        trace.append(objective.detach().numpy())
    return model.eval(),np.stack(trace)


def evaluation(site):
    x,y,q,_,ends,*_ = inputs.cohort(site)
    # Pad after individual normalization, and exclude padding from every comparison.
    visible = [features(torch.tensor(np.vstack([r,u])[None],dtype=torch.float32))[0]
               for r,u in zip(x,q,strict=True)]
    return nn.utils.rnn.pad_sequence(visible,batch_first=True),torch.tensor(y,dtype=torch.float32),ends


@torch.no_grad()
def infer(model,example,direct):
    z,y,ends = example
    raw = model(z,y)
    if not direct:
        shifted = model(z,y.roll(1,dims=1))
    out = []
    for i,n in enumerate(np.diff(np.r_[0,ends])):
        part = raw[i:i+1,:n].double()
        if direct:
            out.append(project(part[0,:,:1].numpy()))
        else:
            p,u,s = params(part)
            values = [win(*a)[0].mean(2)[0] for a in
                      [(torch.ones_like(p),u,s),(p,u,torch.ones_like(s)),
                       params(shifted[i:i+1,:n].double()),(p,u,s)]]
            out.append(torch.stack(values,1).numpy())
    return np.vstack(out)


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_hurdle_plan.md',PLAN)
    return shared.program(root)


def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    bank = sources.load()
    held = {s:evaluation(s) for s in inputs.SITES}
    files = {}
    estimates = {s:[] for s in held}
    started = time.monotonic()
    for seed in SEEDS:
        for direct in [True,False]:
            model,trace = fit(bank,seed,direct)
            path = root/f'weights{seed}_{int(direct)}.npz'
            with path.open('xb') as f:
                np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
            files[path.name] = inputs.sha(path)
            replay = Ordinal().eval()
            with np.load(path) as f:
                replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
            for s,example in held.items():
                estimates[s].append(infer(replay,example,direct))
            print(seed,direct,round(time.monotonic()-started,2),flush=True)
    for s,blocks in estimates.items():
        matrix = np.stack([np.column_stack([d,h]) for d,h in zip(blocks[::2],blocks[1::2],strict=True)])
        pred = np.column_stack([matrix[:,:,-1].T,matrix.mean(0)])
        ends = held[s][2]
        check(pred.shape==(ends[-1],len(RAW)) and np.isfinite(pred).all(),'Forecasts')
        for person in np.split(pred,ends[:-1]):
            np.testing.assert_allclose(person,project(person),rtol=0.,atol=2.e-11)
        path = root/(s+'.npz')
        with path.open('xb') as f:
            np.savez(f,ends=ends,pred=pred,names=RAW,individual=matrix)
        files[path.name] = inputs.sha(path)
    check(lock==program(root),'Source changed')
    note = dict(study=926,plan=PLAN,lock=lock,bank=sources.PIN,test=inputs.SITES,files=files,seeds=SEEDS,
                steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(inputs.write(root/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
