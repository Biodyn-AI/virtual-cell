"""991. Transfer conditional order probabilities from heterogeneous reference panels."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch

from scripts import systems_protein_costain as parent
from scripts.five_expected_rank_run import checked,check,read,write

source,prior,base,save = parent.source,parent.prior,parent.base,parent.save
ROOT = prior.BASE/'2026-12-19-systems-protein-costain'
PLAN = 'e923cea62b8a6945e26758021d6183164b60b3087226a5ab500195ff533f0b33'
CACHE = parent.CACHE
MODES = ('order','displaced','additive','residual','no_order','personal','peers','no_match','mean','no_direct')
NAMES = ['orderflow991']+['orderflow991/'+k for k in MODES[1:]]
REQUIRED = ['full','previous','costain983',NAMES[1],NAMES[2],NAMES[4],NAMES[7]]
products,records = parent.products,parent.records


def program(root):
    checked(prior.REPO/'docs/systems_protein_orderflow_plan.md',PLAN)
    return parent.program(root)


def center(x,axis,floor):
    return (x-x.mean(axis,keepdims=True))/np.maximum(floor,x.std(axis,keepdims=True))


def ranks(x):
    return 3*((rankdata(x,axis=-2)-.5)/x.shape[-2]-.5)


def cell_groups(x):
    visible = np.vstack([np.column_stack((center(np.log1p(a.astype(float)),0,.3).clip(-3,3),ranks(a)))
                         for a in x])
    planes = np.random.default_rng(991).normal(size=(32,2,10))
    for matrix in planes:
        u = np.round(visible@matrix.T,8)
        cuts = np.quantile(u,[.25,.5,.75],axis=0)
        index = (u[:,None,:]>=cuts).sum(1)@np.array([4,1])
        yield np.split(index,np.cumsum(list(map(len,x)))[:-1])


def transfer_weights(x,y):
    check(len(x)==len(y)>1 and y.shape[1:]==(128,6),'Local reference panel')
    logs = [np.log1p(a.astype(float)) for a in x]
    panel = np.stack([np.r_[a.mean(0),a.std(0),(a>0).mean(0)] for a in logs])
    rx = np.stack([ranks(a)[:128] for a in x])
    rxy = ranks(y).transpose(0,2,1)@rx/128
    ly = np.log1p(y.astype(float))
    target = np.concatenate((np.stack((ly.mean(1),ly.std(1),(ly>0).mean(1)),axis=2),rxy),axis=2)
    def distance(u):
        z = center(u,0,.02)
        return ((z[:,None]-z[None,:])**2).mean(-1)
    eye = np.broadcast_to(np.eye(len(y)),(6,len(y),len(y)))
    peers = (1-eye)/(len(y)-1)
    score = -.5*(distance(panel)+distance(target).transpose(2,0,1))
    score = np.where(eye>0,-np.inf,score)
    matched = np.exp(score-score.max(-1,keepdims=True))
    return np.stack((eye,peers,matched/matched.sum(-1,keepdims=True)))


def orders(y):
    f = y.transpose(0,2,1).astype(float)
    return .5*np.sign(f[:,:,:,None]-f[:,:,None,:])


def transfer(states,signed,w):
    indicator = np.eye(16)[states]
    freq = indicator.sum(1)
    # Block sums over all ordered pairs in each person. Never compare raw counts
    # from different people, even in the matching or pooled estimates.
    counts = freq[:,:,None]*freq[:,None,:]
    terms = indicator.transpose(0,2,1)[:,None]@(signed@indicator[:,None])
    numerator = w@terms.transpose(1,0,2,3).reshape(6,len(states),-1)
    denominator = w@counts.reshape(len(states),-1)
    return (numerator/(denominator+8)).reshape(*w.shape[:3],16,16)


def split(h,r,q):
    main = h@r
    remaining = h-main[...,None]+main[...,None,:]
    return main,12*np.einsum('rmist,it->rmis',remaining,q)


def features(x,y,direct):
    widths = [len(a)-128 for a in x]
    check(min(widths)>0 and direct.shape==(sum(widths),6),'Visible query axes')
    rules = [(orders(b),transfer_weights(x,b)) for b in (y,np.roll(y,1,axis=1))]
    total = np.zeros((2,3,2,len(direct),6))
    for groups in cell_groups(x):
        ref = np.stack([g[:128] for g in groups])
        query = [g[128:] for g in groups]
        r = np.bincount(ref.ravel(),minlength=16)/ref.size
        q = np.stack([np.bincount(g,minlength=16)/len(g) for g in query])
        for k,(signed,w) in enumerate(rules):
            a,b = split(transfer(ref,signed,w),r,q)
            for block,z in enumerate((a,b)):
                total[k,:,block] += np.concatenate([z[:,:,j,:][:,:,g] for j,g in enumerate(query)],
                                                    axis=2).transpose(0,2,1)
    raw = total.reshape(12,len(direct),6)/32
    terms = np.stack([raw,raw*(2*direct-1)],axis=1).reshape(24,len(direct),6)
    for block in np.split(terms,np.cumsum(widths)[:-1],axis=1):
        block -= block.mean(1,keepdims=True)
    return terms


def build(root,lock):
    cache = read(checked(parent.ROOT/'masked'/'issued.json',CACHE))
    check(cache['source']==parent.parent.NETWORK and cache['study']==973,'Direct estimate')
    folder = root/'profiles'
    folder.mkdir()
    files = {}
    for site,people in source.site_map().items():
        name = site+'.npz'
        with np.load(checked(parent.ROOT/'masked'/name,cache['files'][name])) as f:
            direct,ids,ends = f['direct'][0],f['ids'],f['ends']
        references,visible = [],[]
        for (key,pin),cells in zip(people.items(),np.split(ids,ends[:-1]),strict=True):
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                check(not np.intersect1d(cells,f['reference_ids']).size,'Duplicate cell')
                references.append(f['y'])
                visible.append(np.vstack([f['x'],f['query']]))
        extra = features(visible,np.stack(references),direct)
        check(extra.shape==(24,len(ids),6) and np.isfinite(extra).all(),'Invalid features')
        files[name] = save(folder/name,ids=ids,ends=ends,direct=direct,extra=extra)
        print(site,len(ids),flush=True)
    return write(folder/'issued.json',dict(study=991,lock=lock,source=CACHE,files=files))


def selections():
    terms = np.arange(286,298).reshape(3,2,2)
    for mode in MODES:
        extra = {'displaced':terms+12,'additive':terms[:,0,:],'residual':terms[:,1,:],
                 'no_order':terms[:0],'personal':terms[:1],'peers':terms[1:],
                 'no_match':terms[:2]}.get(mode,terms)
        direct = np.arange(215) if mode=='no_direct' else np.r_[0:215,285]
        yield mode,np.r_[direct,215:285,extra.ravel()],len(direct)


def issue(root,index,lock,profiles):
    sites = source.site_map()
    note = read(checked(root/'profiles'/'issued.json',profiles))
    check(note['lock']==lock and note['source']==CACHE,'Unrecognized conditional comparisons')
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
    return write(dest/'issued.json',dict(study=991,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=archive['replay'],profiles=profiles,proofs=proofs,files=files))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path(sys.argv[1])
    lock = program(dest)
    print(build(dest,lock) if sys.argv[2]=="profiles" else issue(dest,int(sys.argv[2]),lock,sys.argv[3]))
