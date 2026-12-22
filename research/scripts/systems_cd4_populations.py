"""952. Learn cell neighborhoods from four auxiliary proteins measured in training only."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn

from scripts import systems_cd4_marginal as regression
from scripts import systems_cd4_reconcile as previous
from scripts.systems_cd4_precision import earlier, shared, sources, inputs, check, project


PLAN = 'b9a7aa99483c9c7f565bd3fa40e68301ca49477692312f79c4748ccd3473f58e'
SEEDS = (5952,6952,7952)
STEPS = 3500
FITS = ('full','parallel','latent','shifted')
MODES = ('parallel','latent','shifted','uniform','displaced','full')
RAW = ['patterns952/'+str(k) for k in (*SEEDS,'initial',*MODES)]


def load():
    with np.load(inputs.checked(sources.BANK,sources.PIN)) as f:
        x,y = f['x'],f['y']
        source,owners = f['source'],f['owners']
        mass = f['mass']
    bank = []
    for lab in np.unique(source):
        group = []
        for owner in np.unique(owners[source==lab]):
            take = owners==owner
            visible = np.concatenate([x[take],y[take,:,1:2]],axis=2)
            group.append((visible,y[take,:,0],y[take,:,2:],mass[owner]))
        bank.append(group)
    return bank


def draw(rng,bank):
    group = bank[rng.integers(len(bank))]
    mass = np.array([s[-1] for s in group])
    indices = rng.choice(len(group),6,replace=False,p=mass/mass.sum())
    rows = []
    for index in indices:
        x,y,aux,_ = group[index]
        block = rng.integers(len(y))
        order = rng.permutation(256)
        rows.append((x[block,order],y[block,order],aux[block,order]))
    return tuple(np.stack(a).astype('f') for a in zip(*rows,strict=True))


def assignments(counts):
    """Split a count tie over both sides of the cutoff before taking products."""
    v = counts.transpose(1,2).contiguous()
    ordered = v.sort().values
    lo = torch.searchsorted(ordered,v)
    hi = torch.searchsorted(ordered,v,right=True)
    threshold = v.new_tensor([.75,.75,.75,.5])[None,:,None]*counts.size(1)
    high = ((hi-threshold)/(hi-lo)).clamp(0,1)
    p = torch.ones_like(high[:,:1])
    for h in high.split(1,1):
        p = torch.cat([p*(1.-h),p*h],1)
    return p.transpose(1,2)


def contrast(h,p,valid):
    """Pool within a person. Eight mean cells regularize every pattern center."""
    mask = valid[:,:,None]
    mean = (h*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True)
    weights = p*mask
    centers = (weights.mT@h+8.*mean)/(weights.sum(1)[:,:,None]+8.)
    return h-p@centers


class Populations(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
        self.classify = nn.Linear(40,16)
        self.combine = nn.Sequential(nn.Linear(96,48),nn.SiLU())
        self.basis = nn.Linear(48,24)
        self.initial = nn.Linear(48,1,bias=False)
        self.decode = nn.Sequential(nn.Linear(54,48),nn.SiLU(),nn.Linear(48,1,bias=False))

    def forward(self,z,y,valid,uniform):
        n = y.size(1)
        h = self.encode(z)
        scores = self.classify(h)
        p = torch.full_like(scores,1./16) if uniform else scores.softmax(2)
        features = self.combine(torch.cat([h,contrast(h,p,valid),p],2))
        baseline = self.initial(features)
        basis = self.basis(features).tanh()
        basis = basis-basis[:,:n].mean(1,keepdim=True)
        rank = shared.ranks(y[:,:,None])-.5
        observed = torch.cat([rank-baseline[:,:n],(y>0).float()[:,:,None],y.log1p()[:,:,None]/3],2)
        mean = observed.mean(1,keepdim=True)
        update = regression.update(basis[:,:n],basis[:,n:],observed-mean)
        delta = self.decode(torch.cat([features[:,n:],update,mean.expand_as(update)],2))
        first = baseline[:,n:]
        rank = first+update[:,:,:1]+delta
        return torch.cat([rank,first,p[:,n:].square().sum(2,keepdim=True)],2),scores


def fit(bank,seed,mode):
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng([952,seed])
    torch.manual_seed(seed)
    net = Populations()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
    valid = torch.ones(6,256,dtype=torch.bool)
    trace = []
    for _ in range(STEPS):
        x,y,a = draw(rng,bank)
        fraction = 1.
        if noise.random()<.5:
            fraction = 10.**noise.uniform(-1.,0.)
            y = noise.binomial(y.astype(np.int64),fraction).astype(np.float32)
        z = earlier.features(torch.from_numpy(x))
        cd4 = torch.from_numpy(y)
        opt.zero_grad(set_to_none=True)
        pred,logits = net(z,cd4[:,:128],valid,mode=='parallel')
        estimate = pred[:,:,:2]-pred[:,:,:2].mean(1,keepdim=True)+.5
        error = (estimate-shared.ranks(cd4[:,128:,None])).square().mean((0,1))
        loss = error[0]+.15*error[1]
        if mode!='latent':
            target = assignments(torch.from_numpy(a))
            if mode=='shifted':
                target = target.roll(1,1)
            loss = loss-.01*(target*logits.log_softmax(2)).sum(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        trace.append([*error.detach().tolist(),loss.item(),fraction])
    return net.eval(),np.asarray(trace)


@torch.no_grad()
def infer(net,example,mode):
    z,y,ends = example
    lengths = np.diff(np.r_[0,ends])
    valid = torch.arange(z.size(1))[None,:]<torch.as_tensor(lengths[:,None]+y.size(1))
    output,scores = net(z,y.roll(1,1) if mode=='displaced' else y,valid,mode in ('uniform','parallel'))
    terms,prevalence = [],[]
    probs = scores.softmax(2).double().numpy()
    for person,n,p in zip(output.double().numpy(),lengths,probs,strict=True):
        terms.append(np.column_stack([project(person[:n,:2]),person[:n,2]]))
        prevalence.append(p[:n+y.size(1)].mean(0))
    return np.vstack(terms),np.stack(prevalence)


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_populations_plan.md',PLAN)
    return previous.program(root)


def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    bank = load()
    held = {s:earlier.evaluation(s) for s in inputs.SITES}
    files = {}
    forecasts = {s:[] for s in held}
    started = time.monotonic()
    for seed in SEEDS:
        runs = {s:{} for s in held}
        for mode in FITS:
            net,trace = fit(bank,seed,mode)
            path = root/f'weights{seed}_{mode}.npz'
            with path.open('xb') as f:
                np.savez(f,trace=trace,**{k:v.numpy() for k,v in net.state_dict().items()})
            files[path.name] = inputs.sha(path)
            replay = Populations().eval()
            with np.load(path) as f:
                replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
            for site,example in held.items():
                for variant in (('uniform','displaced','full') if mode=='full' else (mode,)):
                    runs[site][variant] = infer(replay,example,variant)
            print(seed,mode,round(time.monotonic()-started,2),flush=True)
        for site in held:
            forecasts[site].append(runs[site])
    for site,items in forecasts.items():
        matrix = np.stack([np.stack([r[k][0] for k in MODES],1) for r in items])
        prevalence = np.stack([np.stack([r[k][1] for k in FITS],1) for r in items])
        terms = matrix.mean(0)
        ends = held[site][2]
        pred = np.column_stack([matrix[:,:,-1,0].T,terms[:,-1,1],terms[:,:,0]])
        check(pred.shape==(ends[-1],len(RAW)) and np.isfinite(matrix).all(),'Predictions')
        np.testing.assert_allclose(prevalence.sum(-1),1.,rtol=0.,atol=2.e-7)
        for person in np.split(pred,ends[:-1]):
            np.testing.assert_allclose(person,project(person),rtol=0.,atol=2.e-11)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,individual=matrix,terms=terms,prevalence=prevalence,ends=ends,names=RAW)
        files[path.name] = inputs.sha(path)
    check(lock==program(root),'Changed program')
    record = dict(study=952,plan=PLAN,lock=lock,bank=sources.PIN,test=inputs.SITES,files=files,
                  seeds=SEEDS,steps=STEPS,torch=str(torch.__version__),numpy=np.__version__)
    print(inputs.write(root/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
