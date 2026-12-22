"""947. Fit scale corrections in the combined predictor instead of copying a raw shift."""
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_cd4_precision_score as base
from scripts import systems_cd4_scale as model
from scripts import systems_cd4_marginal_score as previous_score
from scripts import systems_cd4_feedback as feedback
from scripts import systems_cd4_feedback_score as earlier
from scripts.systems_cd4_feedback import previous,inputs,prior,check,projected,SITES,weight


PLAN = '8cc7336043dff75d4dafcd2fa09a94cfe27512d0ff96ee28bc73f067c9b9f912'
ISSUED = '9fa8a209462ff6fa87ec321aa3a3fc3db1847f750daa884c42d840975f7bcee2'
MODES = ('absent','rank','single','rotated','replace','full')
NAMES = ['reconcile947/'+k for k in (*MODES[:-1],'linear','tree')]+['reconcile947']


def program(root):
    inputs.checked(root/'repo/docs/systems_cd4_reconcile_plan.md',PLAN)
    return model.program(root)


def channels(terms,old,adapted,mode):
    if mode=='replace':
        replacement = terms.copy()
        replacement[:,-1,0] = adapted[:,-1]
        return base.channels(replacement,old,'full')
    raw,cross = base.channels(terms,old,'full')
    if mode=='absent':
        return raw,cross
    rank = adapted[:,{'single':0,'rotated':1}.get(mode,2)]
    fields = np.column_stack([raw,rank-.5])
    if mode=='rank':
        return fields,cross
    current,initial,error = terms[:,-1].T
    change = rank-current
    interaction = np.column_stack([error,current-old,current-initial,abs(change)])
    return fields,np.column_stack([cross,change[:,None]*interaction])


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
        if mode=='full':
            column = raw.shape[1]+3
            rank = extra[:n,3]
            coef['slope'] = coef[mode][column]/max(.01,np.sqrt(w@((rank-w@rank)**2)))
            check(np.isfinite(coef['slope']),'Invalid slope')
        tree = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=160,
                 learning_rate=.055,l2_regularization=10.,early_stopping=False,random_state=894)
        tree.fit(fields[:n],residual,sample_weight=w*n)
        boost = tree.predict(fields[n:])
        if mode=='full':
            output.extend([linear,boost])
        output.append(.5*(linear+boost))
    return start[n:,None]+np.column_stack(output),coef


def issue(root,index):
    lock = program(root)
    train,test = previous.split(index)
    scaled = root.parent/'2026-12-19-systems-cd4-scale'
    receipt = inputs.read(scaled/'issued.json',ISSUED)
    check(receipt['pairs']==model.PAIRS and receipt['lock']==model.program(scaled),'Scale issue')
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
            for recorded in (f['ends'],original[site][1],distribution[site][1],neural[site][1]):
                np.testing.assert_equal(ends,recorded)
            blocks = [np.split(a,ends[:-1]) for a in (f['neural'],f['fields'],original[site][0][:,-1],
                      distribution[site][2],neural[site][2],adjusted)]
            rows = []
            for r,n,z,h,t,u,a,zero in zip(parts[site],*blocks,distribution[site][3],strict=True):
                raw,cross = feedback.design((r,n,z),'full')
                previous_raw,products = previous_score.channels(t,h,zero,'full')
                rows.append((r[0],np.column_stack([raw,h-.5,previous_raw]),
                             np.column_stack([cross,products]),u,t[:,-1,0],a))
            parts[site] = rows
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s][0]) for s in train}
    pred,coef = learn(parts,train,test,targets)
    folder = root.parent/'2026-12-19-systems-cd4-precision-score'
    older = inputs.read(folder/f'pair{index}.json',model.PAIRS[index])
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
            np.savez(out,pred=estimates,ends=ends,names=NAMES)
        files[path.name] = inputs.sha(path)
    check(begin==len(pred) and lock==program(root) and np.isfinite(pred).all(),'Issue fail')
    note = dict(study=947,plan=PLAN,issued=ISSUED,features=earlier.FEATURES,
                lock=lock,train=train,test=test,files=files,names=NAMES)
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]))
