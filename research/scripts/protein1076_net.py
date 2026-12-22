"""Cross-assay masked transfer from new PBMC protein panels with matched replay."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scripts import protein1070_issue as graph
from scripts.protein1048_issue import net
from scripts.protein1076_sources import SAMPLES,REGISTER
from scripts.protein1070_issue import checked,read,write,bank
from scripts.protein1048_net import pooled,basis,ranks

ARMS = ('all','old','cite','displaced')
PLAN = 'f37064399f15f426fdd52546546974b874fc3b3e10b8e595e12a5afcf7ccfff9'
STEPS = 512
PROGRAMS = [SAMPLES['GSE158013'],SAMPLES['GSE156473']+SAMPLES['GSE156474']+SAMPLES['GSE166188'],
            SAMPLES['GSE282881']]
CITE = [[5123955],[4732114,4732116]]


def partial(model,z,ref,hidden):
    """The 1048 forward pass with only acquired responses placed in the 11 known slots."""
    n = ref.size(1)
    h = model.encode(z)
    start = model.prior(h)
    rank = ranks(ref)-.5
    t = z.new_zeros(len(z),n,3,11)
    t[:,:,:,hidden] = torch.stack([rank-start[:,:n,hidden],(ref>0).float(),rank.abs()],dim=2)
    t = t.flatten(2)
    average = t.mean(1,keepdim=True)
    shared = pooled(basis(model.shared(h),n),t-average)
    remaining = t-shared[:,:n]
    remaining = remaining-remaining.mean(1,keepdim=True)
    x = basis(model.personal(torch.cat([h,shared],2)),n)
    a = x[:,:n]
    eye = torch.eye(24,device=a.device,dtype=a.dtype)
    private = x[:,n:]@torch.linalg.solve(a.mT@a+6.*eye,a.mT@remaining)
    pooled_query = shared[:,n:]
    local = remaining.abs().mean(1,keepdim=True)
    summary = torch.cat([h[:,n:],pooled_query,private,average.expand_as(private),
                         local.expand_as(private)],2)
    base = start[:,n:]
    first = base+pooled_query[:,:,:11]
    final = first+private[:,:,:11]+model.decode(summary)
    return tuple(net.twin.center(y[:,:,hidden])+.5 for y in (final,first,base))


def roles(available,rng):
    if rng.random()<.5:
        split = min(5,len(available)-1)
        order = rng.permutation(available).tolist()
        return sorted(order[:split]),sorted(order[split:])
    return [k for k in available if k<5],[k for k in available if k>=5]


def displace(x,hidden):
    displaced = x.copy()
    displaced[:,:,hidden] = np.roll(x[:,:,hidden],1,1)
    return displaced


def library(programs,rng):
    return 'GSM'+str(rng.choice(programs[rng.integers(len(programs))]))


def episodes(seed,aux,old):
    for step in range(STEPS):
        rng = np.random.default_rng([seed,1076,step])
        x,y = net.twin.draw(rng,old)
        replay = np.concatenate([x[:4,:320],y[:4,:320]],2)
        new,cite = 'old','old'
        batches = [replay]*4
        available = list(range(11))
        if step%3==0:
            new,cite = library(PROGRAMS,rng),library(CITE,rng)
            available = np.flatnonzero(np.isfinite(aux[new][0])).tolist()
            rows = rng.choice(4096,1280,replace=False).reshape(4,320)
            batches = [aux[new][rows],replay,aux[cite][rows],aux[new][rows]]
        measured,hidden = roles(available,rng)
        if step%3==0:
            batches[-1] = displace(batches[-1],hidden)
        # Fill absent slots only while drawing count noise. No absent slot enters model or loss.
        varied = [net.variation(np.nan_to_num(z),seed,step,'full')[0] for z in batches]
        yield varied,measured,hidden,(new,cite)


def train(root,lock,counts):
    assert __debug__ and torch.get_num_threads()==1
    net.frozen(root,'net',lock)
    checked(Path('docs/protein1076_plan.md'),PLAN)
    checked(Path('docs/protein1076_assignment.md'),REGISTER)
    record = read(checked(root/'counts.json',counts))
    assert record['old']==net.twin.sources.PIN
    checked(root/'acquisition.json',record['inputs'])
    with np.load(checked(root/'panels.npz',record['sha256'])) as f:
        aux = {k:f[k] for k in f.files}
    assert all(v.shape==(4096,11) for v in aux.values())
    assert all(np.isfinite(aux['GSM'+str(i)]).all() for g in CITE for i in g)
    parent = graph.base.ROOT
    receipt = read(checked(parent/'issued.json',graph.base.PARENT))
    pins = read(checked(parent/'profiles/issued.json',receipt['profiles']))['fits']
    nets = graph.old.networks(parent,pins)
    old = net.twin.load()
    files = {}
    for seed in net.SEEDS:
        import copy
        models = [copy.deepcopy(nets[seed,'full']).train() for _ in ARMS]
        opts = [torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.025) for m in models]
        schedule = [torch.optim.lr_scheduler.CosineAnnealingLR(o,STEPS,eta_min=.00004) for o in opts]
        trace,masks,sources = [],[],[]
        start = time.monotonic()
        for step,(batches,inputs,hidden,origin) in enumerate(episodes(seed,aux,old),1):
            step_losses = []
            for model,opt,adjust,batch in zip(models,opts,schedule,batches,strict=True):
                cells = torch.from_numpy(batch)
                opt.zero_grad(set_to_none=True)
                pred = partial(model,net.features(cells[:,:,inputs],inputs),cells[:,:128,hidden],hidden)
                terms = net.loss(pred,ranks(cells[:,128:,hidden]))
                terms.sum().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                adjust.step()
                step_losses.append(terms.detach().tolist())
            trace.append(step_losses)
            masks.append([1 if i in inputs else 2 if i in hidden else 0 for i in range(11)])
            sources.append(origin)
            if step%64==0:
                print(seed,step,round(time.monotonic()-start,1),flush=True)
        for arm,model in zip(ARMS,models,strict=True):
            name = f'{seed}_{arm}.npz'
            files[name] = bank.save(root/name,**{k:v.numpy() for k,v in model.state_dict().items()})
        name = f'trace{seed}.npz'
        files[name] = bank.save(root/name,trace=np.array(trace),masks=np.array(masks),sources=np.array(sources))
    net.frozen(root,'net',lock)
    print(write(root/'trained.json',dict(study=1076,plan=PLAN,lock=lock,counts=counts,steps=STEPS,
                                         parent=graph.base.PARENT,files=files)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    train(Path(sys.argv[1]),*sys.argv[2:])
