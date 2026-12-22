"""904. Change only the measured count representation in personal regression."""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import ndtri
import torch

from scripts import systems_cd4_personal as personal
from scripts.systems_cd4_personal import previous,inputs,prior,check,SEEDS,STEPS,SITES


PLAN = '9f4b156edb9d33e53cf4d4cc43ebba2bcd383645c0e0d3d0f434921a5ae98114'
MODES = ('relative','ordinal')
NET = {k:[v.replace('neural903',k+'904/network') for v in personal.NET] for k in MODES}
BLENDS = {k:[v.replace('personal903',k+'904') for v in personal.BLENDS] for k in MODES}
BLENDS['ordinal'][-1] = 'invariant904'
NAMES = [name for mode in MODES for name in NET[mode]+BLENDS[mode]]


def features(v,mode):
    check(mode in MODES,'Unknown representation')
    if mode=='relative':
        z = personal.features(v)
        z[:,12:18] = 0.
        return z
    p = inputs.ranks(v)
    ties = np.empty_like(p)
    for j,col in enumerate(v.T):
        _,ix,count = np.unique(col,return_inverse=True,return_counts=True)
        ties[:,j] = count[ix]/len(v)
    u = p-.5
    return np.column_stack([3.*u,ndtri(p).clip(-3.,3.),ties,4.*u*abs(u)]).astype('f')


def sources(train,test,mode):
    check(any((train,test)==previous.split(j) for j in range(3)),'Unexpected laboratory pair')
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    sites = {}
    for site in train:
        x,y,q,*_ = inputs.cohort(site)
        people = []
        for key,a,b,u in zip(metadata[site],x,y,q,strict=True):
            raw = reader(site,key)
            np.testing.assert_array_equal(raw[:,1],u[:,5])
            people.append((features(np.vstack([a,u]),mode),np.r_[b,raw[:,0]]))
        sites[site] = people
    return sites


def program(root):
    listing = root/'program.sha256'
    paths = {r[66:]:r[:64] for r in listing.read_text().splitlines()}
    check(__debug__ and paths['docs/systems_cd4_invariant_plan.md']==PLAN and
          all(inputs.sha(inputs.REPO/k)==v==inputs.sha(root/'repo'/k) for k,v in paths.items()),'Source changed')
    return inputs.sha(listing)


def run_mode(root,index,mode,train,test,files):
    sites = sources(train,test,mode)
    held,counts = {},{}
    for s in test:
        x,y,q,_,ends,*_ = inputs.cohort(s)
        counts[s] = float(np.vstack(q).sum(1).mean())
        examples = []
        for a,b,u in zip(x,y,q,strict=True):
            raw = np.vstack([a,u])
            z = features(raw,mode)
            if mode=='ordinal':
                transformed = 1.+np.arange(1,7)*raw.astype(float)**2
                np.testing.assert_array_equal(features(transformed,mode),z)
            examples.append((z,b))
        held[s] = examples,ends
    estimates = {s:[] for s in test}
    started = time.monotonic()
    for seed in SEEDS:
        model,trace = personal.fit(sites,seed)
        path = root/f'weights{index}_{mode}_{seed}.npz'
        with path.open('xb') as f:
            np.savez(f,trace=trace,**{k:v.numpy() for k,v in model.state_dict().items()})
        files[path.name] = inputs.sha(path)
        replay = personal.Personal().eval()
        with np.load(path) as f:
            replay.load_state_dict({k:torch.from_numpy(f[k]) for k in replay.state_dict()})
        for s in test:
            pred = personal.infer(model,held[s][0])
            np.testing.assert_array_equal(personal.infer(replay,held[s][0]),pred)
            estimates[s].append(pred)
        print(index,mode,seed,round(time.monotonic()-started,2),flush=True)
    for s in test:
        matrix = np.stack(estimates[s])
        pred = np.column_stack([matrix[:,:,2].T,matrix.mean(0)[:,[0,1,3,2]]])
        check(pred.shape==(held[s][1][-1],len(NET[mode])) and np.isfinite(pred).all(),'Forecasts')
        path = root/f'{mode}_{s}.npz'
        with path.open('xb') as f:
            np.savez(f,ends=held[s][1],pred=pred,net=NET[mode],individual=matrix)
        files[path.name] = inputs.sha(path)
    return counts


def issue(root,index):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    train,test = previous.split(index)
    files = {}
    counts = [run_mode(root,index,k,train,test,files) for k in MODES]
    check(counts[0]==counts[1] and lock==program(root),'Changed inputs or program')
    note = dict(study=904,plan=PLAN,lock=lock,train=train,test=test,files=files,seeds=SEEDS,
                steps=STEPS,torch=str(torch.__version__),numpy=np.__version__,means=counts[0])
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]))
