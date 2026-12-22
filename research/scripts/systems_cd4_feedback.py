"""924. Transfer local estimates of reference error to new CD4 queries."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_cd4_reliability as masked
from scripts import systems_cd4_adaptation as base
from scripts.systems_cd4_adaptation import previous,inputs,check,prior,projected,SITES,weight
from scripts.systems_cd4_conditional import LOCAL,PINS


PLAN = '88ceaaa674af1cd80fda53ce10c4c7e59956627387942989f970e80655329401'
REF = '649d42e13b09b8b770ada69d64002c2392ab977bba9ff23f850fb1e72a5ab1c5'
MODES = ('absent','neural','laboratory','displaced','full')
NAMES = ['feedback924/'+k for k in (*MODES[:-1],'linear','tree')]+['feedback924']


def reference(y,order,pred):
    check(np.array_equal(order,masked.partition(len(y))) and pred.shape==(len(y),8,16,3),'Reference order')
    count = np.take_along_axis(y,order,axis=1).reshape(len(y),8,16)
    ranks = inputs.ranks(count.transpose(2,0,1)).transpose(1,2,0)
    error = pred-pred.mean(2,keepdims=True)-((ranks-.5)*16/15)[:,:,:,None]
    i,j = np.triu_indices(3)
    values = np.concatenate([error,error[:,:,:,i]*error[:,:,:,j]],axis=3)
    restored = np.empty((len(y),128,9))
    restored[np.arange(len(y))[:,None],order] = values.reshape(len(y),128,9)
    return restored


def smooth(x,q,same,values,width):
    # The same distances serve both intact and displaced controls.
    w = cdist(q,x,metric='sqeuclidean')
    w *= -.5/width**2
    np.exp(w,out=w)
    w *= 1.+7.*same
    mass = w.sum(1)
    count = mass**2/np.maximum(np.einsum('ij,ij->i',w,w),1.e-200)
    return (w@values+32.*values.mean(0))/(mass[:,None]+32.),count/len(x)


def feedback(values,fraction,pred):
    i,j = np.triu_indices(3)
    matrix = np.zeros((len(values),3,3))
    matrix[:,i,j] = values[:,3:]
    matrix[:,j,i] = values[:,3:]
    # The Lagrange multiplier imposes a unit sum. Negative coefficients are legal.
    direction = np.linalg.solve(matrix+.0005*np.eye(3),np.ones((len(values),3,1)))[:,:,0]
    w = direction/direction.sum(1,keepdims=True)
    forecast = (pred*w).sum(1)
    bias = (values[:,:3]*w).sum(1)
    deviations = (pred[:,1:]-pred[:,:1])*w[:,1:]
    return np.column_stack([values[:,:3],w,forecast,bias,forecast-bias,
                            values[:,:3].mean(1),deviations,fraction])


def profile(x,q,ref,pred):
    encoded = []
    for r,u in zip(x,q,strict=True):
        counts = np.vstack([r,u])
        log = np.log1p(counts.astype(float))
        z = (log-log.mean(0))/log.std(0).clip(.15)
        features = np.column_stack([3*(inputs.ranks(counts)-.5),z.clip(-4.,4.)])
        features[:,[0,5,6,11]] *= 1.5
        encoded.append(features)
    references = np.vstack([a[:128] for a in encoded])
    owner = np.repeat(np.arange(len(q)),128)
    both = np.concatenate([ref,np.roll(ref,1,axis=1)],axis=2).reshape(-1,18)
    lab = feedback(np.broadcast_to(both[:,:9].mean(0),(len(pred),9)),np.ones(len(pred)),pred)
    blocks = []
    ends = np.cumsum(list(map(len,q)))
    for k,(rows,p) in enumerate(zip(encoded,np.split(pred,ends[:-1]),strict=True)):
        local = [smooth(references,rows[128:],owner==k,both,h) for h in (1.5,3.)]
        blocks.append(np.column_stack([feedback(val[:,i:i+9],n,p)
                                       for i in [0,9] for val,n in local]))
    return np.column_stack([lab,np.vstack(blocks)])


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_feedback_plan.md',PLAN)
    return masked.program(root)


def cache(root):
    lock = program(root)
    directory = root.parent/'2026-12-19-systems-cd4-reliability'
    neural = root.parent/'2026-12-19-systems-cd4-shared'
    regression,source = base.local_archive(root,LOCAL)
    hidden = inputs.read(directory/'issued.json',REF)
    networks = inputs.read(neural/'issued.json',masked.ISSUE)
    check(hidden['net']==masked.ISSUE and hidden['lock']==masked.program(directory) and
          networks['lock']==masked.net.program(neural),'Changed masked forecasts')
    files = {}
    folder = root/'features'
    folder.mkdir()
    for site in SITES:
        key = site+'.npz'
        x,y,q,_,ends,*_ = inputs.cohort(site)
        with np.load(inputs.checked(directory/key,hidden['files'][key])) as f:
            ref = reference(y,f['order'],f['pred'])
        with np.load(inputs.checked(regression/key,source['files'][key])) as f:
            np.testing.assert_array_equal(f['ends'],ends)
            gp = f['pred'][:,-1]
        with np.load(inputs.checked(neural/key,networks['files'][key])) as f:
            np.testing.assert_array_equal(f['ends'],ends)
            check(f['net'].tolist()==masked.net.NET,'Network order')
            pred = np.column_stack([gp,f['pred'][:,[-1,-3]]])
        fields = profile(x,q,ref,pred)
        check(fields.shape==(ends[-1],65) and np.isfinite(fields).all(),'Invalid risk estimate')
        with (folder/key).open('xb') as f:
            np.savez(f,ends=ends,neural=pred[:,1:],fields=fields)
        files[key] = inputs.sha(folder/key)
        print(site,fields.shape,flush=True)
    print(inputs.write(root/'features.json',dict(plan=PLAN,lock=lock,files=files,reference=REF)),flush=True)


def design(row,mode):
    baseline,neural,fields = row
    raw,cross = base.design(baseline,'absent')
    if mode=='absent':
        return raw,cross
    raw = np.column_stack([raw,neural-.5])
    if mode=='neural':
        return raw,cross
    cols = {'laboratory':slice(0,13),'displaced':slice(39,65),'full':slice(13,39)}
    return np.column_stack([raw,fields[:,cols[mode]]]),cross


def learn(parts,train,test,targets):
    check(set(train)==set(targets) and not set(train).intersection(test) and
          any(previous.split(j)==(train,test) for j in range(3)),'Receiving outcome')
    rows = [r for s in train+test for r in parts[s]]
    w = np.concatenate([weight(np.cumsum([len(r[0][0]) for r in parts[s]])) for s in train])/len(train)
    n = len(w)
    start = np.concatenate([r[0][0] for r in rows])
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
    lock = program(root)
    info = inputs.read(root/'features.json',pin)
    check(info['plan']==PLAN and info['lock']==lock and info['reference']==REF,'Changed features')
    train,test = previous.split(index)
    parts,views = base.assemble(root,LOCAL)
    for site in SITES:
        key = site+'.npz'
        with np.load(inputs.checked(root/'features'/key,info['files'][key])) as f:
            ends = views[site][1]
            np.testing.assert_array_equal(f['ends'],ends)
            parts[site] = list(zip(parts[site],np.split(f['neural'],ends[:-1]),
                                   np.split(f['fields'],ends[:-1]),strict=True))
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s][0]) for s in train}
    pred,coef = learn(parts,train,test,targets)
    baseline = root.parent/'2026-12-19-systems-cd4-adaptation'
    older = inputs.read(baseline/f'pair{index}.json',PINS[index])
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
        with np.load(inputs.checked(baseline/path.name,older['files'][path.name])) as f:
            np.testing.assert_allclose(estimates[:,0],f['pred'][:,0],rtol=0.,atol=2.e-12)
        with path.open('xb') as out:
            np.savez(out,pred=estimates,ends=ends,names=NAMES)
        files[path.name] = inputs.sha(path)
    check(begin==len(pred) and lock==program(root) and np.isfinite(pred).all(),'Issue fail')
    note = dict(study=924,plan=PLAN,features=pin,lock=lock,
                train=train,test=test,files=files,names=NAMES)
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    if sys.argv[2]=='cache':
        cache(Path(sys.argv[1]))
    else:
        issue(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
