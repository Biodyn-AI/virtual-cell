"""Study 894. Fit a shared CD4 error correction without either receiving cohort."""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_protein_cd8_score as prior
from scripts import systems_protein_cd8_inputs as inputs
from scripts.repeat_percentile_projection import project

LOCK = {
    "dpt/issued.json": "650bb8a40c32fa5bd9ad0b63341c9126636b77f601c1b834a2ae544cf8b20af1",
    "models/Berlin.json": "3e3cdbfb8a8c9b07c39c049a41af1fd43355a03e36c1f6b5496399f6fbf10310",
    "models/CAVA.json": "92b331bd19fbab4219461c689176c584e863500ced2101d28bdd113111184df4",
    "models/Immuno.json": "6681d7cd7a90cda7fbe0d39ea27a06333e0cdcd3c780baa066f8676937a90c3d",
    "models/Melbourne.json": "ab5c692f452e842dc61974daf59d583dbbbb2bb5bb5ced7904562b18f51c80d2",
    "models/Miami.json": "471a29ded9a73ef8ab2d9cd43f5af7d1ad9749c18e953d5c3b75740c4811d065",
    "models/Stanford.json": "313085da42db502408f43fb2f2d5003ae69773dc793e01325ae09080151a3ced",
    "public/issued.json": "00bfd5437bf87c7385ecfdecb784207ccaf7ebff389fd0082e1279d223c6760a"
}
PLAN = 'e261af6bb90a085ce37f061c4ff0600bf3a421a21f10840255e21b6bcd2e319b'
ANCHOR = [prior.PRIMARY,'tabicl_adjusted','dpt_adjusted']
PENALTY = .015
CONTROLS = ['center','linear','tree','simple','direct','stack','stack_tree','no_basis']
METHODS = ['transfer894/'+name for name in CONTROLS]+['transfer894']
SITES = inputs.SITES
check = inputs.check


def split(index):
    check(index in (0,1,2),'Invalid site pair')
    pair = SITES[2*index:2*index+2]
    return [s for s in SITES if s not in pair],pair


def outcome(site,allowed,metadata,reader,queries):
    check(site in allowed,'Attempt to request a held outcome')
    values = []
    for key,q in zip(metadata[site],queries,strict=True):
        raw = reader(site,key)
        np.testing.assert_array_equal(raw[:,1],q[:,5])
        values.append(inputs.ranks(raw[:,0]))
    return np.concatenate(values)


def source():
    methods,banks = prior.validate([LOCK[f'models/{s}.json'] for s in SITES],
                                  LOCK['public/issued.json'],LOCK['dpt/issued.json'])
    check(methods==prior.model.NAMES+inputs.PUBLIC+prior.dpt.METHODS,'Changed model order')
    return methods,banks


def context(names,p,x,q,y):
    # The old diagnostic can contain cross-site training information. Drop before
    # constructing anything, including spread and disagreement summaries.
    check(len(set(names))==len(names)==p.shape[1] and names.count(prior.DIAGNOSTIC)==1,'Names')
    anchor = p[:,[names.index(k) for k in ANCHOR]].mean(1)
    estimates = np.delete(p,names.index(prior.DIAGNOSTIC),axis=1)
    centered = estimates-estimates.mean(0)
    ranks = inputs.ranks(q)
    logs = np.log1p(q)
    z = (logs-logs.mean(0))/logs.std(0).clip(.15)
    ties = np.empty_like(ranks)
    for j,v in enumerate(q.T):
        _,i,c = np.unique(v,return_inverse=True,return_counts=True)
        ties[:,j] = c[i]/len(q)
    person = np.r_[(x==0).mean(0),(q==0).mean(0),inputs.ranks(y).std(),anchor.std()]
    raw = np.column_stack([ranks,ranks-.5-z/np.sqrt(12),ties,(q==0),np.tile(person,(len(q),1)),
                           estimates.std(1),centered])
    # Quadratic Bernstein basis, a smooth 3 by 3 partition of the rank plane.
    a,b = [np.column_stack([(1-t)**2,2*t*(1-t),t*t]) for t in (ranks[:,0],ranks[:,5])]
    basis = (a[:,:,None]*b[:,None,:]).reshape(len(q),9)
    slopes = np.column_stack([np.ones(len(q)),anchor-.5,estimates-anchor[:,None]])
    interactions = (basis[:,:,None]*slopes[:,None,:]).reshape(len(q),-1)
    # A per-person intercept cancels under rank projection.
    return anchor,centered,raw,interactions-interactions.mean(0)


def linear(z,x,y,w):
    system = (z.T*w)@z+PENALTY*np.eye(z.shape[1])
    coef = solve(system,z.T@(w*y),assume_a='pos')
    return x@coef,coef


def predict(parts,train,test,y,w):
    def stack(k,sites):
        return np.concatenate([parts[s][k] for s in sites])
    a,b = stack(0,train),stack(0,test)
    target = y-a
    def features(j):
        z,x = stack(j,train),stack(j,test)
        mu = w@z
        sd = np.sqrt(w@((z-mu)**2)).clip(.01)
        return (z-mu)/sd,(x-mu)/sd
    f,g = features(1)
    z,x = features(2)
    u,v = features(3)
    broad = np.column_stack([z,u])
    new = np.column_stack([x,v])
    def boost(first,second,response):
        reg = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=160,
                 learning_rate=.055,l2_regularization=10.,early_stopping=False,random_state=894)
        reg.fit(first,response,sample_weight=w*len(w))
        return reg.predict(second)
    plain,pcoef = linear(z,x,target,w)
    full,fcoef = linear(broad,new,target,w)
    basic,bcoef = linear(f,g,target,w)
    # Keep the tree model identical for the paired basis ablation.
    smooth = boost(z,x,target)
    pooled = boost(z,x,y)
    other = boost(f,g,target)
    pred = np.column_stack([b,b+full,b+smooth,b+plain,pooled,b+basic,b+other,
                            b+.5*(plain+smooth),b+.5*(full+smooth)])
    return pred,dict(simple=pcoef,stack=bcoef,linear=fcoef)


def program(root):
    lock = {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}
    check(__debug__ and lock.get('docs/systems_cd4_transfer_plan.md')==PLAN and
          all(inputs.sha(inputs.REPO/k)==v and inputs.sha(root/'repo'/k)==v for k,v in lock.items()),
          'Wrong program')
    return inputs.sha(root/'program.sha256')


def issue(root,index):
    lock = program(root)
    train,test = split(index)
    names,banks = source()
    parts,weights = {},{}
    for site in SITES:
        p,ends,queries = banks[site]
        x,y,q,_,order,_,_ = inputs.cohort(site)
        np.testing.assert_equal(ends,order)
        rows = [context(names,raw,x[i],cell,y[i]) for i,(raw,cell) in
                enumerate(zip(np.split(p,ends[:-1]),queries,strict=True))]
        parts[site] = tuple(np.concatenate(block) for block in zip(*rows,strict=True))
        weights[site] = np.concatenate([np.full(len(cell),1./(len(q)*len(cell))) for cell in q])
    # Each process opens only the four permitted historical source outcomes.
    metadata = inputs.manifest()
    priorreader = prior.prior
    reader = priorreader.load_module(priorreader.BANK/'read_targets.py',priorreader.READER).read_targets
    target = np.concatenate([outcome(s,train,metadata,reader,banks[s][2]) for s in train])
    w = np.concatenate([weights[s] for s in train])/len(train)
    check(abs(w.sum()-1.)<1.e-12 and w.min()>0 and np.isfinite(target).all(),'Source weights')
    pred,coeff = predict(parts,train,test,target,w)
    files = {}
    start = 0
    for s in test:
        ends = banks[s][1]
        estimates = np.vstack([project(p) for p in np.split(pred[start:start+ends[-1]],ends[:-1])])
        check(estimates.shape==(ends[-1],len(METHODS)) and np.isfinite(estimates).all(),'Invalid prediction')
        path = root/(s+'.npz')
        with path.open('xb') as out:
            np.savez(out,pred=estimates,ends=ends,methods=METHODS,**coeff)
        files[s] = inputs.sha(path)
        start += ends[-1]
    check(start==len(pred),'Incorrect split')
    record = dict(train=train,test=test,fit=len(w),queries=int(start),program=lock,files=files)
    print(index,inputs.write(root/f'pair{index}.json',record),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]))
