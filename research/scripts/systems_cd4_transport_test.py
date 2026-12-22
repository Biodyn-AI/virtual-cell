"""900. Learn the value of balanced reference maps in four historical cohorts."""
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_cd4_transport as maps
from scripts import systems_cd4_transfer as previous
from scripts import systems_cd4_public as engines
from scripts.systems_cd4_transfer import inputs,prior,check,project,SITES

PUBLIC_LOCK = 'd57cf9a06f289d0de63ded6f371ae9290c612b3283980066eb63b19f69ce7df8'
JOIN = '49725c7ad00350fe6de2cc05432093bd6647180a5efa05a3048565d4caa26ce1'
ISSUE = '3be86e9a22074ca532fa20c4ec96058349ac170291af08ef309b0e1fe6534b1b'
PENALTY = .00001
EIGHT = ['eight/'+name for name in previous.METHODS]
BASE = ['center','stack','stack_tree','raw','raw_tree','balanced','balanced_tree',
        'local','local_tree','rotated','rotated_tree']
BLOCKS = dict(absent=list(range(5)),local=[0,1,2,3,4,7,8],rotated=[0,1,2,3,4,9,10],balanced=list(range(7)))
CAL = ['transport900/'+k for k in ['absent','local_fit','rotated_fit']]+['transport900']
NAMES = EIGHT+['map/'+k for k in BASE]+CAL


def combine(matrix):
    """Solve a convex simplex problem by checking its at most 127 support sets."""
    n = len(matrix)
    check(1<=n<=7 and np.allclose(matrix,matrix.T) and np.linalg.eigvalsh(matrix).min()>-1.e-10,
          'Invalid validation Gram matrix')
    a = matrix+PENALTY*np.eye(n)
    weight = None
    loss = np.inf
    for mask in range(1,1<<n):
        ix = np.flatnonzero([(mask>>j)&1 for j in range(n)])
        v = np.linalg.solve(a[np.ix_(ix,ix)],np.ones(len(ix)))
        if min(v)<=0:
            continue
        w = np.zeros(n)
        w[ix] = v/v.sum()
        risk = w@a@w
        if risk<loss:
            weight,loss = w,risk
    gap = loss-(a@weight).min()
    check(abs(gap)<1.e-10,'Nonoptimal blend')
    return weight,float(gap)


def context(names,p,e,x,q,y):
    # Rebuild the 894 pipeline with only the public ensemble count changed.
    columns = inputs.PUBLIC+prior.dpt.METHODS
    replaced = p.copy()
    index = [names.index(k) for k in columns]
    replaced[:,index] = e
    baseline = previous.context(names,replaced,x,q,y)
    # Separately give the new method the entire reference-only model bank.
    original = p[:,index]
    return (*baseline,np.column_stack([baseline[1],original-original.mean(0)]))


def data(root,pin):
    pub = engines.ROOT/'predictions'
    info = inputs.read(pub/'issued.json',pin)
    check(info['study']==895 and info['lock']==PUBLIC_LOCK and info['join']==JOIN
          and info['methods']==engines.METHODS and info['sites']==SITES,'Wrong public models')
    folder = root.parent/'2026-12-19-systems-cd4-transport'
    meta = inputs.read(folder/'issued.json',ISSUE)
    check(meta['plan']==maps.PLAN and list(meta['sites'])==SITES,'Changed matching')
    names,banks = previous.source()
    parts,views = {},{}
    for s in SITES:
        p,ends,queries = banks[s]
        x,y,q,ids,order,_,ref = inputs.cohort(s)
        np.testing.assert_equal(ends,order)
        archive = inputs.read(pub/(s+'.json'),info['receipts'][s])
        check(archive['file']==info['files'][s+'.npz'] and archive['site']==s,'Wrong public file')
        with np.load(inputs.checked(pub/(s+'.npz'),archive['file'])) as f:
            e = f['pred']
            np.testing.assert_equal(f['ends'],ends)
            np.testing.assert_equal(f['ids'],ids)
            check(e.shape==(len(ids),6) and np.isfinite(e).all(),'Public forecasts')
        blocks = zip(np.split(p,ends[:-1]),np.split(e,ends[:-1]),q,strict=True)
        rows = [context(names,a,b,x[j],cell,y[j]) for j,(a,b,cell) in enumerate(blocks)]
        parts[s] = tuple(np.concatenate(block) for block in zip(*rows,strict=True))
        with np.load(inputs.checked(folder/(s+'.npz'),meta['sites'][s]['file'])) as f:
            np.testing.assert_equal(f['ends'],ends)
            np.testing.assert_equal(f['ids'],ids)
            np.testing.assert_equal(f['ref'],ref)
            matrices = [f[k] for k in maps.MODES]
        sizes = np.diff(np.r_[0,ends])
        w = np.repeat(1./(len(sizes)*sizes),sizes)
        views[s] = dict(maps=matrices,ends=ends,q=queries,weight=w,public=e)
    return parts,views


def projected(values,ends):
    return np.vstack([project(raw) for raw in np.split(values,ends[:-1])])


def layer(parts,views,train,test,targets):
    """Build validation features with held site labels structurally excluded."""
    check(set(train)==set(targets) and not set(train).intersection(test),'Invalid inner split')
    sites = list(train)+list(test)
    w = np.concatenate([views[s]['weight'] for s in train])/len(train)
    n = len(w)
    start = np.concatenate([parts[s][0] for s in sites])
    target = np.concatenate([targets[s] for s in train])-start[:n]
    stack = np.vstack([parts[s][4] for s in sites])
    raw = np.vstack([parts[s][2] for s in sites])
    # Include the single-member public columns in addition to the replaced 894 columns.
    raw = np.column_stack([raw,stack[:,-6:]])
    output = [start[n:]]
    for j in range(5):
        if j==0:
            visible = stack
        elif j==1:
            visible = raw
        else:
            extra = np.vstack([views[s]['maps'][j-2] for s in sites])
            visible = np.column_stack([raw,extra])
        mu = w@visible[:n]
        std = np.sqrt(w@((visible[:n]-mu)**2)).clip(.01)
        z = (visible-mu)/std
        linear,_ = previous.linear(z[:n],z[n:],target,w)
        tree = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=160,
                 learning_rate=.055,l2_regularization=10.,early_stopping=False,random_state=894)
        tree.fit(z[:n],target,sample_weight=w*n)
        output.extend([start[n:]+linear,start[n:]+tree.predict(z[n:])])
    pred = np.column_stack(output)
    result = {}
    i = 0
    for s in test:
        ends = views[s]['ends']
        result[s] = projected(pred[i:i+ends[-1]],ends)
        i += ends[-1]
    check(i==len(pred) and pred.shape[1]==len(BASE),'Wrong number of held estimates')
    return result


def nested(parts,train,test,views):
    check(len(train)==4 and len(test)==2 and not set(train).intersection(test)
          and set(train)|set(test)==set(SITES),'Receiving labels in training')
    metadata = inputs.manifest()
    source = prior.prior
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s]['q']) for s in train}
    gram = []
    internal = {}
    for site in train:
        other = [s for s in train if s!=site]
        held = layer(parts,views,other,[site],{s:targets[s] for s in other})[site]
        internal[site] = held
        errors = held-targets[site][:,None]
        gram.append((errors.T*views[site]['weight'])@errors)
    pooled = np.mean(gram,axis=0)
    coef = np.zeros((len(BLOCKS),len(BASE)))
    gaps = []
    for j,index in enumerate(BLOCKS.values()):
        coef[j,index],gap = combine(pooled[np.ix_(index,index)])
        gaps.append(gap)
    direct = layer(parts,views,train,test,targets)
    w = np.concatenate([views[s]['weight'] for s in train])/len(train)
    y = np.concatenate([targets[s] for s in train])
    substituted,_ = previous.predict(parts,train,test,y,w)
    forecasts = {}
    start = 0
    for s in test:
        ends = views[s]['ends']
        base = projected(substituted[start:start+ends[-1]],ends)
        change = direct[s]
        fitted = projected(change@coef.T,ends)
        forecasts[s] = np.column_stack([base,change,fitted])
        start += ends[-1]
    return forecasts,internal,coef,np.stack(gram),max(gaps)


def program(root):
    listing = root/'program.sha256'
    paths = {r[66:]:r[:64] for r in listing.read_text().splitlines()}
    check(__debug__ and paths['docs/systems_cd4_transport_plan.md']==maps.PLAN and
          all(inputs.sha(inputs.REPO/k)==v==inputs.sha(root/'repo'/k) for k,v in paths.items()),'Source changed')
    return inputs.sha(listing)


def issue(root,index,pin):
    check(len(pin)==64,'Missing public receipt')
    lock = program(root)
    train,test = previous.split(index)
    parts,views = data(root,pin)
    estimates,inner,beta,gram,gap = nested(parts,train,test,views)
    fit = root/f'learn{index}.npz'
    with fit.open('xb') as f:
        np.savez(f,beta=beta,gram=gram,**inner)
    files = {}
    for site,p in estimates.items():
        dest = root/(site+'.npz')
        ends = views[site]['ends']
        check(p.shape==(ends[-1],len(NAMES)) and np.isfinite(p).all(),'Incomplete bank')
        np.testing.assert_allclose(projected(p,ends),p,atol=2.e-11,rtol=0.)
        with dest.open('xb') as f:
            np.savez(f,ends=ends,pred=p,methods=NAMES)
        files[site] = inputs.sha(dest)
    note = dict(study=900,plan=maps.PLAN,maps=ISSUE,public=pin,lock=lock,
                fit=inputs.sha(fit),train=train,test=test,files=files,gap=gap,weights=beta.tolist())
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
