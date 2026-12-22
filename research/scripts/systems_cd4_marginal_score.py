"""931. Assess out-of-pair transfer of conditional category distributions."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_cd4_marginal as model
from scripts import systems_cd4_hurdle_score as previous_score
from scripts import systems_cd4_feedback as feedback
from scripts import systems_cd4_feedback_score as earlier
from scripts.systems_cd4_feedback import previous,inputs,prior,check,projected,SITES,weight


ISSUED = '56077c07d697652c3c2ba812ddf130689a3e97374108c9e51e09916ee11344bd'
PREVIOUS = '89034fd0e57db24429f0f8c06652eab4cf7e24a7c72a2920421d2a7c4069c2f1'
PAIRS = ["e3139d7107b567cfeed1c7a735e1d97e891315d12e47d3949c0bd3c7041dc4c3","9fd27a3e25aad0c278e8ba66ff1c39fc36c63d9b35bc516542b88e5af990a1c0","54750edee64e1bbc154cc4f59c76600196c7d7e31d212e21823a325a6bdd5939"]
MODES = ('absent','rank',*model.MODES)
TRANSFER = ['marginal931/'+k for k in (*MODES[:-1],'linear','tree')]+['marginal931']
NAMES = model.RAW+TRANSFER


def channels(terms,old,zero,mode):
    if mode=='absent':
        return terms[:,0,:0],terms[:,0,:0]
    if mode=='rank':
        return terms[:,-1,:1]-.5,terms[:,0,:0]
    block = terms[:,model.MODES.index(mode)]
    centered = block[:,1:]-block[:,1:].mean(0)
    rank = block[:,0]
    return np.column_stack([rank-.5,centered]),np.column_stack([zero*centered,(rank-old)[:,None]*centered])


def load_neural(root):
    folder = root.parent/'2026-12-19-systems-cd4-marginal'
    note = inputs.read(folder/'issued.json',ISSUED)
    check(note['study']==930 and note['plan']==model.PLAN and note['lock']==model.program(folder) and
          note['bank']==model.sources.PIN and note['test']==SITES and note['seeds']==list(model.SEEDS)
          and note['steps']==model.STEPS,'Changed 930 fit')
    for seed in model.SEEDS:
        for i in [0,1]:
            key = f'weights{seed}_{i}.npz'
            inputs.checked(folder/key,note['files'][key])
    out = {}
    for site in SITES:
        key = site+'.npz'
        with np.load(inputs.checked(folder/key,note['files'][key])) as f:
            check(f['names'].tolist()==model.RAW,'Changed channels')
            matrix = f['individual']
            terms = matrix.mean(0)
            np.testing.assert_array_equal(terms,f['terms'])
            pred = np.column_stack([matrix[:,:,-1,0].T,terms[:,:,0]])
            np.testing.assert_array_equal(pred,f['pred'])
            out[site] = pred,f['ends'],terms,1.-f['rates'][:,0]/128.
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
    neural = load_neural(root)
    original = previous_score.load_neural(root)
    folder = root.parent/'2026-12-19-systems-cd4-feedback'
    info = inputs.read(folder/'features.json',earlier.FEATURES)
    check(info['lock']==feedback.program(folder) and info['reference']==feedback.REF,'Feedback issue')
    parts,views = feedback.base.assemble(root,feedback.LOCAL)
    for site in SITES:
        key = site+'.npz'
        ends = views[site][1]
        np.testing.assert_equal(ends,neural[site][1])
        with np.load(inputs.checked(folder/'features'/key,info['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            np.testing.assert_equal(ends,original[site][1])
            blocks = [np.split(a,ends[:-1]) for a in
                      (f['neural'],f['fields'],original[site][0][:,-1],neural[site][2])]
            rows = []
            for r,n,z,h,t,zero in zip(parts[site],*blocks,neural[site][3],strict=True):
                raw,cross = feedback.design((r,n,z),'full')
                rows.append((r[0],np.column_stack([raw,h-.5]),cross,t,h,zero))
            parts[site] = rows
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s][0]) for s in train}
    pred,coef = learn(parts,train,test,targets)
    folder = root.parent/'2026-12-19-systems-cd4-hurdle-score'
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
    note = dict(study=931,plan=model.PLAN,issued=ISSUED,features=earlier.FEATURES,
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
    for k in ['transfer894',old.m.EIGHT[-1],'shared916','reliable920','feedback924','hurdle927',*NAMES[:-1]]:
        groups[k] = target,[names.index(k)]
    raw = names.index(model.RAW[-1])
    groups['raw_full'] = raw,[j for j in range(len(labels)) if j!=raw]
    groups['raw_previous'] = raw,[names.index('ordinal926/full')]
    for k in model.RAW[len(model.SEEDS):-1]:
        groups['raw_'+k.split('/')[-1]] = raw,[names.index(k)]
    return labels,spec,groups


def validate(root,pins):
    check(len(pins)==3,'Missing pair')
    lock = model.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-hurdle-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',PREVIOUS)) as f:
        last = json.load(f)
    _,_,old,banks,signature = previous_score.validate(folder,last['pairs'])
    names = old+previous_score.NAMES
    check(last['study']==927 and last['methods']==names and len(last['labels'])==40262 and
          last['lock']==signature and last['pairs']==PAIRS,'Changed field')
    neural = load_neural(root)
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==931 and record['plan']==model.PLAN and record['lock']==lock and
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
    record = dict(study=931,plan=model.PLAN,issued=ISSUED,pairs=pins,lock=lock,previous=PREVIOUS)
    tests = dict(distribution=['marginal931/'+k for k in ('absent','rank','unadjusted','unaugmented')])
    earlier.evaluate(root,folder,last,names,banks,roster,record,tests)


if __name__=='__main__':
    if sys.argv[2]=='score':
        score(Path(sys.argv[1]),sys.argv[3:])
    else:
        issue(Path(sys.argv[1]),int(sys.argv[2]))
