"""957. Test a known aggregate constraint on conditional positive ranks."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
import torch

from scripts import systems_cd4_marginal as network
from scripts import systems_cd4_populations_score as parent
from scripts.systems_cd4_feedback import check, inputs, prior, projected, SITES
from scripts.systems_cd4_feedback_score import audit, prev
from scripts.systems_cd4_scale_score import assess


PLAN = '7ab0a54686cd99a57c37eba7e51f5f8065335da7b10a0aa779262ee7dff5897a'
PREVIOUS = '20a3522be067ccb910b39b6383bc837f022188134a3df6a814d69174b0a14879'
PAIRS = ["0749e0f1350916aae41f6840f03e782750bdd855c59cb5457bfdef96ef6335dc","3be04b9a94e6b21bcaabee372603f3c65d020eb7098fec6c99879dc1adaabea6","18195c04c022f0e067450adb1be8f6f1d4b8826c2d59763fc951c38afa80fcb9"]
TRAINED = '56077c07d697652c3c2ba812ddf130689a3e97374108c9e51e09916ee11344bd'
RAW = ['balanced957/'+k for k in ('coarse','fixed','pooled','full')]
NAMES = RAW+['balance957/'+k for k in ('coarse','fixed','pooled','shifted')]+['balance957']


def balance(probability,rate,groups,fixed=False):
    """Project onto equal aggregate mass in consecutive blocks of positive bins."""
    check(0.<rate<1. and groups in (3,12) and probability.ndim==2 and probability.shape[1]==13
          and (probability>0).all() and np.isfinite(probability).all(),'Invalid mass')
    np.testing.assert_allclose(probability.sum(1),1.,rtol=0.,atol=2.e-14)
    prob = probability.copy()
    if fixed:
        check(abs(1.-prob[:,0].mean()-rate)<1.e-12,'Inconsistent fixed rows')
    target = np.r_[1.-rate,np.full(groups,rate/groups)]
    starts = np.r_[0,1:13:12//groups]
    # Scale each group uniformly. This preserves within-group odds for every cell.
    index = np.r_[0,np.repeat(np.arange(1,groups+1),12//groups)]
    for _ in range(1000):
        mass = np.add.reduceat(prob.mean(0),starts)
        if abs(mass-target).max()<1.e-12:
            return prob
        prob *= (target/mass)[index]
        if fixed:
            prob[:,0] = probability[:,0]
            prob[:,1:] *= ((1.-prob[:,0])/prob[:,1:].sum(1))[:,None]
        else:
            prob /= prob.sum(1,keepdims=True)
    raise ArithmeticError('Joint balancing failed to converge')


def midrank(prob):
    pooled = prob.mean(0)
    return prob@(np.cumsum(pooled)-.5*pooled)


def assign(logits,rate,pooled,offset):
    origin = softmax(logits,axis=1)
    adjusted = logits.copy()
    adjusted[:,0] -= offset
    preserved = softmax(adjusted,axis=1)
    blocks = [balance(origin,rate,3),balance(preserved,rate,12,True),
              balance(origin,pooled,12),balance(origin,rate,12)]
    return np.column_stack([midrank(z) for z in blocks])


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_balance_plan.md',PLAN)
    return parent.model.program(root)


def estimate(raw,base,original,ends):
    # The pooled correction uses the laboratory-calibrated starting estimate.
    changes = raw-original
    shifted = np.concatenate([np.roll(z,1) for z in np.split(changes[:,-1],ends[:-1])])
    corrected = base[:,None]+np.column_stack([changes[:,:3],shifted,changes[:,-1]])
    return np.column_stack([raw,projected(corrected,ends)])


@torch.no_grad()
def issue(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = program(root)
    folder = root.parent/'2026-12-19-systems-cd4-marginal'
    previous = root.parent/'2026-12-19-systems-cd4-populations-score'
    training = inputs.read(folder/'issued.json',TRAINED)
    check(training['lock']==network.program(folder) and training['seeds']==list(network.SEEDS),'930 weights')
    models = []
    for seed in network.SEEDS:
        key = f'weights{seed}_1.npz'
        model = network.Distribution().eval()
        with np.load(inputs.checked(folder/key,training['files'][key])) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
        models.append(model)
    files = {}
    for i,site in enumerate(SITES):
        key = site+'.npz'
        prior_fit = inputs.read(previous/f'pair{i//2}.json',PAIRS[i//2])
        check(prior_fit['lock']==parent.model.program(previous) and site in prior_fit['test'],'953 pair')
        z,y,ends = network.earlier.evaluation(site)
        with np.load(inputs.checked(previous/key,prior_fit['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            check(f['names'].tolist()==parent.TRANSFER,'953 columns')
            base = f['pred'][:,-1]
        with np.load(inputs.checked(folder/key,training['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            rates,shifts = f['rates'],f['shifts']
            original = f['individual'][:,:,[5,5,1,5],0]
            np.testing.assert_equal(rates[:,0],(y.numpy()>0).sum(1))
        logits,individual = [],[]
        for j,model in enumerate(models):
            unpadded = [u[:n] for u,n in zip(model(z,y).double().numpy(),np.diff(np.r_[0,ends]),strict=True)]
            logits.append(np.vstack(unpadded))
            columns = []
            for k,values in enumerate(unpadded):
                columns.append(assign(values,*rates[k,1:],shifts[j,k,-1]))
            individual.append(np.vstack(columns))
        pred = estimate(np.mean(individual,0),base,original.mean(0),ends)
        np.testing.assert_allclose(pred,projected(pred,ends),rtol=0.,atol=2.e-11)
        with (root/key).open('xb') as f:
            np.savez(f,pred=pred,individual=individual,logits=logits,ends=ends,names=NAMES)
        files[key] = inputs.sha(root/key)
        print(site,len(pred),flush=True)
    check(lock==program(root),'Changed program')
    record = dict(study=957,plan=PLAN,lock=lock,previous=PREVIOUS,pairs=PAIRS,trained=TRAINED,
                  files=files,names=NAMES)
    print(inputs.write(root/'issued.json',record),flush=True)


def roster(past):
    names = past+NAMES
    labels,spec = prior.combinations(names)
    target = len(names)-1
    old = prev.prev.old
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = {}
    for key,bank in [('full',names),('separate',names[:-1]),('previous',past),
                     ('individuals',names),('public',public),('conventional_public',competitors)]:
        use = set(bank)
        groups[key] = target,[i for i,(a,b,_) in enumerate(spec) if
            names[a] in use and names[b] in use and i!=target and (key!='individuals' or a==b)]
    for k in parent.prior_score.ANCHORS+['reconcile947','populations953']+NAMES[:-1]:
        groups[k] = target,[names.index(k)]
    raw = names.index(RAW[-1])
    groups['raw_full'] = raw,[j for j in range(len(labels)) if j!=raw]
    groups['raw_previous'] = raw,[names.index('distribution930/full')]
    for k in RAW[:-1]:
        groups['raw_'+k.split('/')[-1]] = raw,[names.index(k)]
    return labels,spec,groups


def score(root,pin):
    folder = root.parent/'2026-12-19-systems-cd4-populations-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',PREVIOUS)) as f:
        last = json.load(f)
    _,_,past,banks,signature = parent.validate(folder,PAIRS)
    names = past+parent.NAMES
    check(last['lock']==signature and last['pairs']==PAIRS and last['methods']==names and
          len(last['labels'])==82017,'Changed 953 field')
    lock = program(root)
    note = inputs.read(root/'issued.json',pin)
    check(note['study']==957 and note['names']==NAMES and note['plan']==PLAN and
          note['lock']==lock and note['pairs']==PAIRS and note['trained']==TRAINED,'Wrong issue')
    for s in SITES:
        p,ends,queries = banks[s]
        key = s+'.npz'
        with np.load(inputs.checked(root/key,note['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            check(f['names'].tolist()==NAMES,'Column order')
            np.testing.assert_equal(f['individual'].mean(0),f['pred'][:,:4])
            np.testing.assert_allclose(f['pred'],projected(f['pred'],ends),rtol=0.,atol=2.e-11)
            banks[s] = np.column_stack([p,f['pred']]),ends,queries
    record = dict(study=957,plan=PLAN,issued=pin,lock=lock,previous=PREVIOUS,pairs=PAIRS)
    tests = dict(balancing=['populations953','balance957/coarse','balance957/fixed','balance957/shifted'])
    labels,spec,groups = roster(names)
    byname = {k:i for i,k in enumerate(labels)}
    before = [byname[k] for k in last['labels']]
    check(before==groups['previous'][1],'Missing previous combinations')
    dest = root/'scores'
    dest.mkdir()
    raw = prior.prior
    reader = raw.load_module(raw.BANK/'read_targets.py',raw.READER).read_targets
    sites,files,identical = {},{},{}
    def compare(job):
        index,(site,metadata) = job
        p,ends,query = banks[site]
        active = groups.copy()
        target,other = groups['full']
        tied,nearest,gap = audit.matches(p,spec,target)
        copies = dict(tied=tied,closest=labels[nearest],gap=gap)
        if tied:
            active['distinct'] = target,[k for k in other if k not in tied]
        rows = []
        for key,z,v in zip(metadata,np.split(p,ends[:-1]),query,strict=True):
            actual = reader(site,key)
            np.testing.assert_equal(actual[:,1],v[:,5])
            rows.append(prior.losses(z,inputs.ranks(actual[:,0]),spec))
        loss = np.stack(rows)
        oldfile = inputs.checked(folder/'scores'/(site+'.npy'),last['files'][site])
        np.testing.assert_allclose(loss[:,before],np.load(oldfile),rtol=0.,atol=2.e-13)
        save = dest/(site+'.npy')
        with save.open('xb') as f:
            np.save(f,loss)
        panel = assess(loss,labels,active,index)
        panel.setdefault('distinct',panel['full'])
        print(site,panel['full']['percent'],panel['full']['winner'],flush=True)
        return site,panel,copies,inputs.sha(save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for site,panel,copies,digest in pool.map(compare,enumerate(inputs.manifest().items())):
            sites[site],identical[site],files[site] = panel,copies,digest
    decide = prev.prev.old.old.decision
    output = dict(**record,methods=labels[:banks[inputs.SITES[0]][0].shape[1]],labels=labels,
                  competitions=groups,files=files,sites=sites,copies=identical,decision=decide(sites),
                  **{key:decide(sites,controls) for key,controls in tests.items()})
    path = dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(output,allow_nan=False).encode(),mtime=0))
    with (dest/'summary.csv').open('x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['site','comparison','model','winner','rank','count','mse','rival_mse','gain_pct',
                         'min_omission_pct','draws','lower_991667_pct','upper_991667_pct'])
        for site,entries in sites.items():
            for k,r in entries.items():
                for size,levels in r['percent_limits'].items():
                    writer.writerow([site,k,r['model'],r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*levels['family']])
    print('Saved',inputs.sha(path),flush=True)


if __name__=='__main__':
    if len(sys.argv)==2:
        issue(Path(sys.argv[1]))
    else:
        score(Path(sys.argv[1]),sys.argv[2])
