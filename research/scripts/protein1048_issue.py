"""Adapt each network using paired cells only, then issue the held forecasts."""
import copy
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import protein1048_net as net
from scripts import protein1044 as previous
from scripts.protein1041_issue import bank, features, moments, solve
from scripts.five_expected_rank_run import checked, check, read, write

NET = '7eddcee41c008fe33dfbfd8bff29effba668b59c30a2736df2acfb70c6ee1632'
PARENT = net.prior.BASE/'2026-12-21-protein-1044'
ISSUE = 'b6e13544387edc9ceddd1123d6fcbf2a6b8c7eaa7bc9b48bafbeca91b12fff9a'
VARIANTS = ('full','fixed','clean','original','displaced','fixed_original','clean_original')
NAMES = ['rehearse1048']+['rehearse1048/'+v for v in (*VARIANTS[1:],'direct','direct_fixed','direct_clean')]


def splits(seed,people):
    stream = np.random.default_rng([seed,1048])
    folds = []
    for _ in range(8):
        order = stream.permuted(np.broadcast_to(np.arange(128),(people,128)),axis=1)
        folds.extend(np.roll(order,32*k,axis=1) for k in range(4))
    return np.stack(folds)


def adapt(original,ref,seed,displaced):
    """No query cells or other receiving cohorts enter rehearsal."""
    model = copy.deepcopy(original).train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.025)
    mean = copy.deepcopy(original).requires_grad_(False)
    trace = []
    for step,ids in enumerate(splits(seed,len(ref)),1):
        block = ref[np.arange(len(ref))[:,None],ids]
        x = net.features(block[:,:,:5],net.VISIBLE)
        target = net.ranks(block[:,96:,5:])
        opt.zero_grad(set_to_none=True)
        forecast = model(x,block[:,:96,5:],net.HIDDEN)
        terms = net.loss(forecast,target.roll(1,1) if displaced else target)
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (16,24,32):
            for avg,current in zip(mean.parameters(),model.parameters(),strict=True):
                avg.lerp_(current.detach(),8./(step-8))
        trace.append(terms.detach().tolist())
    return mean.eval(),np.asarray(trace)


def visible(ref,queries):
    blocks = [net.features(torch.vstack([r[:,:5],torch.as_tensor(q,dtype=r.dtype)])[None],
                           net.VISIBLE)[0] for r,q in zip(ref,queries,strict=True)]
    return torch.nn.utils.rnn.pad_sequence(blocks,batch_first=True),torch.tensor(list(map(len,queries)))


@torch.no_grad()
def predict(model,z,ref,lengths):
    raw = model(z,ref[:,:,5:],net.HIDDEN,lengths)[0]
    return np.vstack([net.twin.project(r[:n]) for r,n in zip(raw.numpy(),lengths,strict=True)])


def networks(root,pins):
    nets = {}
    for seed,pin in zip(net.SEEDS,pins,strict=True):
        report = read(checked(root/f'fit{seed}.json',pin))
        check(report['seed']==seed and report['lock']==NET and report['plan']==net.PLAN and
              report['training']==net.twin.sources.PIN and report['steps']==net.STEPS,'Training')
        for arm in net.ARMS:
            name = f'weights{seed}_{arm}.npz'
            model = net.Recover().eval()
            with np.load(checked(root/name,report['files'][name])) as f:
                check(f['trace'].shape==(net.STEPS,3) and np.isfinite(f['trace']).all(),'Training loss')
                expected = 0 if arm=='fixed' else 3600
                check(np.all(f['panels'][expected:]==np.arange(5)),'Panel')
                model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
            nets[seed,arm] = model
    return nets


def prepare(root,lock,pins,sites):
    nets = networks(root,pins)
    out = root/'profiles'
    out.mkdir()
    files = {}
    for site,people in sites.items():
        ref,queries,ids = previous.inputs(people)
        ref = torch.as_tensor(ref,dtype=torch.float32)
        z,lengths = visible(ref,queries)
        predictions = []
        for seed in net.SEEDS:
            local,losses = {},{}
            for key,source in zip(('full','fixed','clean','displaced'),(*net.ARMS,'full'),strict=True):
                model,trace = adapt(nets[seed,source],ref,seed,key=='displaced')
                local[key] = model
                losses[key] = trace
                filename = f'{site}_{seed}_{key}.npz'
                files[filename] = bank.save(out/filename,trace=trace,
                    **{k:v.numpy() for k,v in model.state_dict().items()})
            local.update(original=nets[seed,'full'],fixed_original=nets[seed,'fixed'],
                         clean_original=nets[seed,'clean'])
            predictions.append(np.stack([predict(local[k],z,ref,lengths) for k in VARIANTS]))
            print(site,seed,len(ids),losses['full'][-1,0],flush=True)
        p = np.stack(predictions)
        name = site+'.npz'
        files[name] = bank.save(out/name,ids=ids,ends=np.cumsum(lengths.numpy()),seeds=p,pred=p.mean(0))
    return write(out/'issued.json',dict(plan=net.PLAN,lock=lock,fits=pins,files=files,names=VARIANTS))


def records(profile,previous_file,people):
    with np.load(profile) as current,np.load(previous_file) as old:
        np.testing.assert_array_equal(current['ids'],old['ids'])
        np.testing.assert_array_equal(current['ends'],old['ends'])
        ids,ends,raw = current['ids'],current['ends'],current['pred']
        a,b = old['anchor'],old['shift']
    check(ends[-1]==len(ids)==raw.shape[1] and np.all(np.diff(ends)>0),'Offsets')
    for key,lo,hi in zip(people,np.r_[0,ends[:-1]],ends,strict=True):
        yield key,a[lo:hi],b[lo:hi],raw[:,lo:hi]


def calibrate(root,lock,index,pin,sites):
    record = read(checked(PARENT/'issued.json',ISSUE))
    old = PARENT/str(index)
    archive = read(checked(old/'issued.json',record['pairs'][index]))
    pair,allowed = archive['pair'],archive['allowed']
    check(pair==list(bank.base.PAIRS[index]) and set(allowed)==set(sites)-set(pair),'Exclusion')
    profiles = read(checked(root/'profiles/issued.json',pin))
    check(profiles['lock']==lock and profiles['names']==list(VARIANTS),'Profile history')
    reader = bank.base.reader()
    folder = root/str(index)
    folder.mkdir()
    grams = np.zeros((4,7,15,15))
    files = {}
    with np.load(checked(old/'fit.npz',archive['files']['fit.npz'])) as f:
        baseline = f['grams'][:,0,0,0]
    for j,site in enumerate([*allowed,*pair]):
        name = site+'.npz'
        profile = checked(root/'profiles'/name,profiles['files'][name])
        frozen = checked(old/name,archive['files'][name])
        forecasts = []
        for key,a,b,raw in records(profile,frozen,sites[site]):
            x = features(a,b,raw)
            if site in allowed:
                error = a-bank.base.targets(reader,allowed,site,key)
                grams[j] += moments(x,error)/len(sites[site])
            else:
                adjusted = a+np.einsum('md,mnkd->mnk',weights,x)
                forecasts.append(np.stack([*[net.twin.project(v) for v in adjusted],*raw[:3]]))
        if j==3:
            np.testing.assert_allclose(grams[:,:,0,0],np.repeat(baseline[:,None],7,axis=1),
                                       atol=2.e-13,rtol=0.)
            weights = solve(grams)
            files['fit.npz'] = bank.save(folder/'fit.npz',weights=weights,grams=grams)
        if site in pair:
            with np.load(profile) as f:
                files[name] = bank.save(folder/name,ids=f['ids'],ends=f['ends'],
                                        pred=np.concatenate(forecasts,1))
    return write(folder/'issued.json',dict(study=1048,pair=pair,allowed=allowed,parent=ISSUE,
                 files=files,lock=lock,names=NAMES,profiles=pin))


def run(root,lock,pins):
    net.frozen(root,'net',NET)
    net.frozen(root,'issue',lock)
    sites = bank.source.site_map()
    profile = prepare(root,lock,pins,sites)
    print('Profiles',profile,flush=True)
    pairs = [calibrate(root,lock,i,profile,sites) for i in range(3)]
    net.frozen(root,'issue',lock)
    return write(root/'issued.json',dict(study=1048,parent=ISSUE,plan=net.PLAN,lock=lock,
                 profiles=profile,pairs=pairs,names=NAMES,sites=list(sites)))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:]))
