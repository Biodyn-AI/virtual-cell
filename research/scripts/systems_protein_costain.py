"""983. Learn the additional evidence from joint versus marginal paired stains."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch

from scripts import systems_protein_crossfit as parent
from scripts.five_expected_rank_run import checked,check,read,write

source,prior,base,save = parent.source,parent.prior,parent.base,parent.save
ROOT = prior.BASE/'2026-12-19-systems-protein-crossfit'
PLAN = 'd1ce26d407c143e2df3772b0f3699e58b63bf1ab694e62d83d2ed6f4cea2c79b'
CACHE = 'fd68d76008353c538cee079a34c8111bb2d9a5a77438c72dfc7489dacceebe1f'
MODES = ('joint','displaced','pair','remainder','no_stain','personal','peers','detect','mean','no_direct')
NAMES = ['costain983']+['costain983/'+k for k in MODES[1:]]
REQUIRED = ['full','previous','crossfit973',NAMES[4],NAMES[1],NAMES[2]]
STATES = (np.arange(64)[:,None]>>np.arange(6))%2


def program(root):
    checked(prior.REPO/'docs/systems_protein_costain_plan.md',PLAN)
    return parent.program(root)


def effects(bits,ranks,p):
    """Tilt every state once. Removing the target's odds factor leaves all other evidence."""
    code = bits@(1<<np.arange(6))
    mass = np.bincount(code,minlength=64)/len(bits)
    rate = mass@STATES
    cov = (STATES.T*mass)@STATES-np.outer(rate,rate)
    np.fill_diagonal(cov,0.)
    delta = (bits*ranks).mean(0)-rate*ranks.mean(0)
    active = (rate>0)&(rate<1)
    delta = np.divide(delta,rate*(1-rate),out=np.zeros(6),where=active)
    t = 6*(p-.5)
    weighted = np.exp(t@STATES.T)*mass
    yes = weighted@STATES
    no = weighted@(1-STATES)
    all_others = yes/(yes+no*np.exp(t))-rate
    # For one input k, the target j probability update is
    # Cov(b_k,b_j) * (exp(t_k)-1) / (1 + P(b_k=1)*(exp(t_k)-1)).
    offset = np.expm1(t)
    additive = (offset/(1+rate*offset))@cov
    return np.stack((additive,3*(all_others-additive)))*delta


def features(y,index,p):
    check(y.shape[1:]==(128,6) and len(y)>1 and p.shape[1:]==(6,),'Six stains')
    blocks = []
    for counts in (y,np.stack([np.roll(y[:,:,j],17*j,axis=1) for j in range(6)],axis=2)):
        rank = (rankdata(counts,axis=1)-.5)/128
        for selector in (np.arange(len(y))==index,np.arange(len(y))!=index):
            r = rank[selector].reshape(-1,6)
            for binary in (counts[selector].reshape(-1,6)>0,r>.5,r>.75):
                blocks.append(effects(binary,r,p))
    x = np.concatenate(blocks)
    return x-x.mean(1,keepdims=True)


def build(root,lock):
    """All receiver features depend on local references and visible-only forecasts."""
    cache = read(checked(ROOT/'masked'/'issued.json',CACHE))
    check(cache['source']==parent.NETWORK and cache['study']==973,'Direct estimate')
    folder = root/'profiles'
    folder.mkdir()
    files = {}
    for site,people in source.site_map().items():
        name = site+'.npz'
        with np.load(checked(ROOT/'masked'/name,cache['files'][name])) as f:
            direct,ids,ends = f['direct'][0],f['ids'],f['ends']
        references = []
        for (key,pin),cells in zip(people.items(),np.split(ids,ends[:-1]),strict=True):
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                check(not np.intersect1d(cells,f['reference_ids']).size,'Duplicate cell')
                references.append(f['y'])
        y = np.stack(references)
        extra = np.concatenate([features(y,i,p) for i,p in enumerate(np.split(direct,ends[:-1]))],axis=1)
        check(extra.shape==(24,len(ids),6) and np.isfinite(extra).all(),'Invalid features')
        files[name] = save(folder/name,ids=ids,ends=ends,direct=direct,extra=extra)
        print(site,len(ids),flush=True)
    return write(folder/'issued.json',dict(study=983,lock=lock,source=CACHE,files=files))


def selections():
    terms = np.arange(286,298).reshape(2,3,2)
    for mode in MODES:
        extra = {'displaced':terms+12,'pair':terms[:,:,0],'remainder':terms[:,:,1],
                 'no_stain':terms[:0],'personal':terms[:1],'peers':terms[1:],
                 'detect':terms[:,0,:]}.get(mode,terms)
        direct = np.arange(215) if mode=='no_direct' else np.r_[0:215,285]
        yield mode,np.r_[direct,215:285,extra.ravel()],len(direct)


def products(x,y):
    err = x.reshape(len(x),-1).copy()
    err[:215] -= y.ravel()
    err[285] -= y.ravel()
    return err@err.T/y.size


def records(root,site,roster,note,folder,replay):
    file = site+'.npz'
    with np.load(checked(root/'profiles'/file,note['files'][file])) as f:
        ids = np.split(f['ids'],f['ends'][:-1])
        direct = np.split(f['direct'],f['ends'][:-1])
        extra = np.split(f['extra'],f['ends'][:-1],axis=1)
    for key,cells,p,e in zip(roster,ids,direct,extra,strict=True):
        name = key+'.npz'
        with np.load(checked(folder/name,replay['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],cells)
            yield key,cells,np.concatenate((f['bank'],p[None],e))


def issue(root,index,lock,profiles):
    sites = source.site_map()
    note = read(checked(root/'profiles'/'issued.json',profiles))
    check(note['lock']==lock and note['source']==CACHE,'Unrecognized residuals')
    past = source.old.ROOT/str(index)
    archive = read(checked(past/'issued.json',source.PINS[index]))
    folder,replay = source.old.recovered(index,archive['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index]) and set(training)==set(sites)-set(pair),'Exclusion')
    for s in training:
        check(set(replay['inner'][s]['training'])==set(training)-{s},'Inner split')
    with np.load(checked(past/'fit.npz',archive['files']['fit.npz'])) as f:
        expected = f['products'][:,:285,:285]
        denom = f['denominators']
        np.testing.assert_array_equal(denom,replay['denom'])
    reader = base.reader()
    grams = []
    for j,site in enumerate(training):
        total = np.zeros((310,310))
        for key,_,x in records(root,site,sites[site],note,folder,replay):
            total += products(x,base.targets(reader,training,site,key))
        total /= len(sites[site])
        np.testing.assert_allclose(total[:285,:285],expected[j],rtol=0.,atol=2.e-14)
        grams.append(total)
        print('Training',site,flush=True)
    grams = np.asarray(grams)
    q = grams/denom[:,None,None]
    weights = np.zeros((len(MODES),310))
    proofs = {}
    for i,(mode,ids,n) in enumerate(selections()):
        weights[i,ids],proofs[mode] = source.adapt.profile(q[:,ids,:][:,:,ids],n,mode!='mean')
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',weights=weights,grams=grams,denom=denom)}
    for site in pair:
        for key,ids,x in records(root,site,sites[site],note,folder,replay):
            raw = (weights@x.reshape(len(x),-1)).reshape(len(MODES),len(ids),6)
            forecast = np.stack([source.project(v) for v in raw])
            check(np.isfinite(forecast).all() and len(forecast)==10,'Forecasts')
            np.testing.assert_allclose(forecast.mean(1),.5,rtol=0.,atol=2e-12)
            files[key+'.npz'] = save(dest/(key+'.npz'),ids=ids,pred=forecast)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=983,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=archive['replay'],profiles=profiles,proofs=proofs,files=files))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path(sys.argv[1])
    lock = program(dest)
    print(build(dest,lock) if sys.argv[2]=="profiles" else issue(dest,int(sys.argv[2]),lock,sys.argv[3]))
