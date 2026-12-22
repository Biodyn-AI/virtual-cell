"""910. Correct CD4 rank using the receiving assay's conditional marker structure."""
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_cd4_transport_test as transport
from scripts import systems_cd4_dependence as dep
from scripts.systems_cd4_transfer import inputs,prior,check,SITES
from scripts.systems_cd4_transport_test import previous,projected

PUBLIC = '730ac305e2109a695b9d7c235b8a89f2c3b7b00c66afcf51b64a2b943f981bdb'
DEP = '1b4cb94d96caf86750e738057a8f0b4d3ec0fa13749f12b90354d000bf30fe00'
LOCAL = ['neighborhood908/'+x for x in ('pooled','additive','no_loading','fixed')]+['neighborhood908']
MODES = ('absent','shifted','odds','no_local','full')
NAMES = ['dependence910/'+k for k in (*MODES[:-1],'linear','tree')]+['dependence910']


def weight(ends):
    sizes = np.diff(np.r_[0,ends])
    check(sizes.min()>0,'Empty participant')
    return np.repeat(1./(len(sizes)*sizes),sizes)


def channels(names,p,e,x,q,y,local,dependent):
    # Reuse the earlier transformation that removes the cross-site diagnostic
    # before computing any moments. Its six extra columns are single-member fits.
    start,_,raw,cross,stack = transport.context(names,p,e,x,q,y)
    original = np.column_stack([raw,stack[:,-6:]])
    moves = np.column_stack([np.ones(len(p)),start-.5,p[:,names.index(prior.PRIMARY)]-start,
                             e[:,1]-start,e[:,4]-start])
    return start,original,cross,moves,local-local.mean(0),dependent


def design(row,mode):
    check(mode in MODES,'Unknown model')
    start,raw,cross,moves,local,summary = row
    if mode!='no_local':
        raw = np.column_stack([raw,local])
        moves = np.column_stack([moves,local[:,-1]+.5-start])
    if mode=='absent':
        return raw,cross
    if mode=='odds':
        return np.column_stack([raw,summary[:,:7]]),cross
    if mode=='shifted':
        summary = np.roll(summary,1,axis=0)
    # Each conditional midrank and its square tilt the same disagreement terms.
    quantiles = summary[:,10::5]-.5
    basis = np.column_stack([quantiles,quantiles**2])
    effect = (basis[:,:,None]*moves[:,None,:]).reshape(len(start),-1)
    return np.column_stack([raw,summary]),np.column_stack([cross,effect-effect.mean(0)])


def local_archive(root,pin):
    directory = root.parent/'2026-12-19-systems-cd4-neighborhood'
    meta = inputs.read(directory/'issued.json',pin)
    check(meta['study']==908 and meta['names']==LOCAL,'Wrong reference models')
    return directory,meta


def assemble(root,pin):
    directory,meta = local_archive(root,pin)
    folder = root.parent/'2026-12-19-systems-cd4-dependence'
    info = inputs.read(folder/'issued.json',DEP)
    check(info['plan']==dep.PLAN and info['lock']==dep.program(folder),'Marker issue')
    pub = transport.engines.ROOT/'predictions'
    registered = inputs.read(pub/'issued.json',PUBLIC)
    names,banks = previous.source()
    parts,views = {},{}
    for site in SITES:
        p,ends,queries = banks[site]
        x,y,q,ids,order,_,ref = inputs.cohort(site)
        np.testing.assert_equal(ends,order)
        name = site+'.npz'
        arrays = []
        for source,digest,key in [(pub,registered['files'][name],'pred'),
                                  (directory,meta['files'][name],'pred'),
                                  (folder,info['sites'][site]['file'],'query')]:
            with np.load(inputs.checked(source/name,digest)) as f:
                np.testing.assert_equal(ids,f['ids'])
                np.testing.assert_equal(ends,f['ends'])
                if source==directory:
                    np.testing.assert_equal(f['names'],LOCAL)
                if source==folder:
                    np.testing.assert_equal(f['ref'],ref)
                arrays.append(f[key])
        blocks = [np.split(a,ends[:-1]) for a in [p,*arrays]]
        parts[site] = [channels(names,b,e,a,u,r,local,z) for (b,e,local,z,a,u,r)
                       in zip(*blocks,x,q,y,strict=True)]
        views[site] = (queries,ends)
    return parts,views


def learn(parts,train,test,targets):
    check(set(train)==set(targets) and not set(train).intersection(test) and
          any(previous.split(j)==(train,test) for j in range(3)),'Receiving outcome')
    rows = [r for s in train+test for r in parts[s]]
    w = np.concatenate([weight(np.cumsum([len(r[0]) for r in parts[s]])) for s in train])/len(train)
    n = len(w)
    start = np.concatenate([r[0] for r in rows])
    target = np.concatenate([targets[s] for s in train])-start[:n]
    output,coef = [],{}
    for mode in MODES:
        fields = [design(r,mode) for r in rows]
        def standardized(j):
            z = np.vstack([v[j] for v in fields])
            z -= w@z[:n]
            return z/np.sqrt(w@(z[:n]**2)).clip(.01)
        raw = standardized(0)
        z = np.column_stack([raw,standardized(1)])
        linear,coef[mode] = previous.linear(z[:n],z[n:],target,w)
        tree = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=160,
                 learning_rate=.055,l2_regularization=10.,early_stopping=False,random_state=894)
        tree.fit(raw[:n],target,sample_weight=w*n)
        boost = tree.predict(raw[n:])
        if mode=='full':
            output.extend([linear,boost])
        output.append(.5*(linear+boost))
    return start[n:,None]+np.column_stack(output),coef


def issue(root,index,pin):
    lock = dep.program(root)
    train,test = previous.split(index)
    parts,views = assemble(root,pin)
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s][0]) for s in train}
    pred,coef = learn(parts,train,test,targets)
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
        with path.open('xb') as f:
            np.savez(f,ends=ends,pred=estimates,names=NAMES)
        files[path.name] = inputs.sha(path)
    check(begin==len(pred) and lock==dep.program(root) and np.isfinite(pred).all(),'Issue fail')
    note = dict(study=910,plan=dep.PLAN,dependent=DEP,local=pin,lock=lock,
                train=train,test=test,files=files,names=NAMES)
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
