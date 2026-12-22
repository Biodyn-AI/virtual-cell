"""953. Evaluate forecasts using training-only surface-marker patterns on three held pairs."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_cd4_populations as model
from scripts import systems_cd4_reconcile as parent
from scripts import systems_cd4_reconcile_score as prior_score
from scripts.systems_cd4_scale_score import assess
from scripts.systems_cd4_feedback_score import audit,prev
from scripts import systems_cd4_precision_score as base
from scripts import systems_cd4_marginal_score as previous_score
from scripts import systems_cd4_feedback as feedback
from scripts import systems_cd4_feedback_score as earlier
from scripts.systems_cd4_feedback import previous,inputs,prior,check,projected,SITES,weight


ISSUED = '5890d23faff9456761a618a328f9cede68fa39baabf4f39bba7e9581b8aab5d3'
PREVIOUS = '7e1f0ded782d1384ac2027320cc51082316d05dc717b15e028778d087f0fbe55'
PAIRS = ["d0b2b45fcb5b9ec5905625731386348ed9b3959b555a4f9d02cde6e90c96b926","617f9fe17ee4ea137ff133cb4917b89da470ea961b92b44fff080900944ed29e","9455b7efee4f8a6acb65eb53c571778b9b56ace969c9b68530198ef00df7afee"]
MODES = ('absent','rank',*model.MODES)
TRANSFER = ['populations953/'+k for k in (*MODES[:-1],'linear','tree')]+['populations953']
NAMES = model.RAW+TRANSFER


def channels(terms,old,mode):
    if mode=='absent':
        return terms[:,0,:0],terms[:,0,:0]
    if mode=='rank':
        return terms[:,-1,:1]-.5,terms[:,0,:0]
    updated,initial,concentration = terms[:,model.MODES.index(mode)].T
    return (np.column_stack([updated-.5,initial-.5,concentration]),
            np.column_stack([concentration*(updated-initial),concentration*(updated-old)]))


def load_neural(root):
    folder = root.parent/'2026-12-19-systems-cd4-populations'
    note = inputs.read(folder/'issued.json',ISSUED)
    check(note['study']==952 and note['plan']==model.PLAN and note['lock']==model.program(folder) and
          note['bank']==model.sources.PIN and note['test']==SITES and note['seeds']==list(model.SEEDS)
          and note['steps']==model.STEPS,'Changed 952 fit')
    for seed in model.SEEDS:
        for mode in model.FITS:
            key = f'weights{seed}_{mode}.npz'
            inputs.checked(folder/key,note['files'][key])
    out = {}
    for site in SITES:
        key = site+'.npz'
        with np.load(inputs.checked(folder/key,note['files'][key])) as f:
            check(f['names'].tolist()==model.RAW,'Changed channels')
            matrix = f['individual']
            terms = matrix.mean(0)
            np.testing.assert_array_equal(terms,f['terms'])
            pred = np.column_stack([matrix[:,:,-1,0].T,terms[:,-1,1],terms[:,:,0]])
            np.testing.assert_array_equal(pred,f['pred'])
            out[site] = pred,f['ends'],terms
    return out


def learn(parts,train,test,targets):
    check(set(train)==set(targets) and not set(train).intersection(test) and
          any(previous.split(j)==(train,test) for j in range(3)),'Receiving outcome')
    ordered = [row for s in train+test for row in parts[s]]
    w = np.concatenate([weight(np.cumsum([len(r[0]) for r in parts[s]])) for s in train])/len(train)
    n = len(w)
    start,raw,cross = [np.concatenate(v) for v in zip(*(row[:3] for row in ordered),strict=True)]
    residual = np.concatenate([targets[s] for s in train])-start[:n]
    def scale(a):
        z = a-w@a[:n]
        return z/np.sqrt(w@(z[:n]**2)).clip(.01)
    output,coef = [],{}
    for mode in MODES:
        extra,products = [np.vstack(v) for v in zip(*(channels(*r[3:],mode) for r in ordered),strict=True)]
        fields = scale(np.column_stack([raw,extra]))
        z = np.column_stack([fields,scale(np.column_stack([cross,products]))])
        linear,coef[mode] = previous.linear(z[:n],z[n:],residual,w)
        tree = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=160,
                 learning_rate=.055,l2_regularization=10.,early_stopping=False,random_state=894)
        tree.fit(fields[:n],residual,sample_weight=w*n)
        boost = tree.predict(fields[n:])
        if mode=='full':
            output.extend([linear,boost])
        output.append(.5*(linear+boost))
    return start[n:,None]+np.column_stack(output),coef


def issue(root,index):
    lock = model.program(root)
    train,test = previous.split(index)
    scaled = root.parent/'2026-12-19-systems-cd4-scale'
    receipt = inputs.read(scaled/'issued.json',parent.ISSUED)
    check(receipt['pairs']==parent.model.PAIRS and receipt['lock']==parent.model.program(scaled),'Scale issue')
    learned = load_neural(root)
    neural = base.load_neural(root)
    distribution = previous_score.load_neural(root)
    original = previous_score.previous_score.load_neural(root)
    folder = root.parent/'2026-12-19-systems-cd4-feedback'
    info = inputs.read(folder/'features.json',earlier.FEATURES)
    check(info['lock']==feedback.program(folder) and info['reference']==feedback.REF,'Feedback issue')
    parts,views = feedback.base.assemble(root,feedback.LOCAL)
    for site in SITES:
        key = site+'.npz'
        ends = views[site][1]
        with np.load(inputs.checked(scaled/key,receipt['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            adjusted = f['adapted'].T
        with np.load(inputs.checked(folder/'features'/key,info['files'][key])) as f:
            for recorded in (f['ends'],original[site][1],distribution[site][1],neural[site][1],learned[site][1]):
                np.testing.assert_equal(ends,recorded)
            blocks = [np.split(a,ends[:-1]) for a in (f['neural'],f['fields'],original[site][0][:,-1],
                      distribution[site][2],neural[site][2],adjusted,learned[site][2])]
            rows = []
            for r,n,z,h,t,u,a,b,zero in zip(parts[site],*blocks,distribution[site][3],strict=True):
                raw,cross = feedback.design((r,n,z),'full')
                previous_raw,products = previous_score.channels(t,h,zero,'full')
                raw947,products947 = parent.channels(u,t[:,-1,0],a,'full')
                rows.append((r[0],np.column_stack([raw,h-.5,previous_raw,raw947]),
                             np.column_stack([cross,products,products947]),b,a[:,-1]))
            parts[site] = rows
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s][0]) for s in train}
    pred,coef = learn(parts,train,test,targets)
    folder = root.parent/'2026-12-19-systems-cd4-reconcile'
    older = inputs.read(folder/f'pair{index}.json',PAIRS[index])
    files = {}
    fit = root/f'weights{index}.npz'
    with fit.open('xb') as f:
        np.savez(f,**coef)
    files[fit.name] = inputs.sha(fit)
    begin = 0
    for s in test:
        ends = views[s][1]
        estimates = projected(pred[begin:begin+ends[-1]],ends)
        begin += ends[-1]
        path = root/(s+'.npz')
        with np.load(inputs.checked(folder/path.name,older['files'][path.name])) as f:
            np.testing.assert_allclose(estimates[:,0],f['pred'][:,-1],rtol=0.,atol=2.e-12)
        with path.open('xb') as out:
            np.savez(out,pred=estimates,ends=ends,names=TRANSFER)
        files[path.name] = inputs.sha(path)
    check(begin==len(pred) and lock==model.program(root) and np.isfinite(pred).all(),'Issue fail')
    note = dict(study=953,plan=model.PLAN,issued=ISSUED,features=earlier.FEATURES,
                lock=lock,train=train,test=test,files=files,names=TRANSFER)
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


def roster(past):
    names = past+NAMES
    labels,spec = prior.combinations(names)
    target = len(names)-1
    old = earlier.prev.prev.old
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = {}
    for key,bank in [('full',names),('separate',names[:-1]),('previous',past),
                     ('individuals',names),('public',public),('conventional_public',competitors)]:
        use = set(bank)
        groups[key] = target,[i for i,(a,b,_) in enumerate(spec) if
            names[a] in use and names[b] in use and i!=target and (key!='individuals' or a==b)]
    for k in prior_score.ANCHORS+['reconcile947']+NAMES[:-1]:
        groups[k] = target,[names.index(k)]
    raw = names.index(model.RAW[-1])
    groups['raw_full'] = raw,[j for j in range(len(labels)) if j!=raw]
    groups['raw_previous'] = raw,[names.index('scale943/raw')]
    for k in model.RAW[len(model.SEEDS):-1]:
        groups['raw_'+k.split('/')[-1]] = raw,[names.index(k)]
    return labels,spec,groups


def historical(root,pins):
    """Reconstruct the last two additions to the 942 bank with their original file checks."""
    lock = parent.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-scale'
    before = root.parent/'2026-12-19-systems-cd4-precision-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',prior_score.PREVIOUS)) as f:
        last = json.load(f)
    _,_,past,banks,_ = parent.base.validate(before,parent.model.PAIRS)
    names = past+parent.base.NAMES+parent.model.NAMES
    earlier = inputs.read(folder/'issued.json',parent.ISSUED)
    check(last['study']==943 and last['methods']==names and len(last['labels'])==63551 and
          last['lock']==earlier['lock']==parent.model.program(folder) and last['issued']==parent.ISSUED and
          earlier['pairs']==parent.model.PAIRS and len(pins)==3,'Changed earlier field')
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==947 and record['plan']==parent.PLAN and record['lock']==lock and
              record['issued']==parent.ISSUED and record['features']==parent.earlier.FEATURES and
              record['names']==parent.NAMES and (record['train'],record['test'])==parent.previous.split(i),'Issue')
        key = f'weights{i}.npz'
        inputs.checked(root/key,record['files'][key])
        for site in record['test']:
            p,ends,query = banks[site]
            key = site+'.npz'
            with np.load(inputs.checked(folder/key,earlier['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==parent.model.NAMES,'Baseline order')
                old = f['pred']
            with np.load(inputs.checked(root/key,record['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==parent.NAMES,'Column order')
                new = f['pred']
                np.testing.assert_allclose(new[:,0],p[:,-1],rtol=0.,atol=2.e-12)
                np.testing.assert_allclose(new,projected(new,ends),rtol=0.,atol=2.e-11)
            banks[site] = np.column_stack([p,old,new]),ends,query
    check(list(banks)==SITES and sum(len(q[0]) for q in banks.values())==107323,'Incomplete queries')
    return names+parent.NAMES,banks,lock


def validate(root,pins):
    check(len(pins)==3,'Missing pair')
    lock = model.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-reconcile'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',PREVIOUS)) as f:
        last = json.load(f)
    names,banks,signature = historical(folder,PAIRS)
    check(last['study']==947 and last['methods']==names and len(last['labels'])==68587 and
          last['lock']==signature and last['pairs']==PAIRS,'Changed field')
    neural = load_neural(root)
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==953 and record['plan']==model.PLAN and record['lock']==lock and
              record['issued']==ISSUED and record['features']==earlier.FEATURES and
              record['names']==TRANSFER and (record['train'],record['test'])==previous.split(i),'Issue')
        key = f'weights{i}.npz'
        inputs.checked(root/key,record['files'][key])
        for site in record['test']:
            p,ends,queries = banks[site]
            key = site+'.npz'
            np.testing.assert_equal(ends,neural[site][1])
            with np.load(inputs.checked(root/key,record['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==TRANSFER,'Wrong columns')
                np.testing.assert_allclose(f['pred'][:,0],p[:,-1],rtol=0.,atol=2.e-12)
                new = np.column_stack([neural[site][0],f['pred']])
                np.testing.assert_allclose(new,projected(new,ends),rtol=0.,atol=2.e-11)
            ready[site] = np.column_stack([p,new]),ends,queries
    check(list(ready)==SITES and sum(len(q[0]) for q in ready.values())==107323,'Incomplete queries')
    return folder,last,names,ready,lock


def score(root,pins):
    folder,last,names,banks,lock = validate(root,pins)
    record = dict(study=953,plan=model.PLAN,issued=ISSUED,lock=lock,previous=PREVIOUS,pairs=pins)
    tests = dict(populations=['populations953/'+k for k in ('absent','parallel','shifted','latent')])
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
    if sys.argv[2]=='score':
        score(Path(sys.argv[1]),sys.argv[3:])
    else:
        issue(Path(sys.argv[1]),int(sys.argv[2]))
