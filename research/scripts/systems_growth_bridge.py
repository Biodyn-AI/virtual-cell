"""1026. Predict local distribution shifts from other pairs on separate plates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_persistence_score as prior
from scripts import systems_growth_consensus as fit
from scripts.systems_growth_signal import training
from scripts.systems_growth_factors import codes

base,grid,identity = prior.base,prior.src.grid,prior.src.identity
PARENT = 'ec85e95a54385572cf4b16cb02d5e5d032ace587e730b04077bf85e19b113f3f'
PLAN = '9d32a2a96c1ad24db7b3e31c443ed96c75f4627e96dcbeb2e004afdfebe9e048'
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-bridge'
MODES = ['timeless','uniform','rawpair','meanvote','daily','direct','pooled','ridge','tree','full']
NAMES = [k+'1026' for k in MODES[:-1]]+['bridge1026']


def baseline(raw):
    a,b = raw[:,:,1].T
    low = np.minimum(a,b)
    return np.where(low<0.,low,np.minimum(a,100.)*np.minimum(b,100.)/100.)


def states(raw):
    level = baseline(raw).clip(-50.,100.)
    h = (1.-abs(level[:,None]-np.arange(-50.,101.,50.))/50.).clip(min=0.)
    risk = (raw[:,:,1].max(1)-90.)/25.
    curvature = abs(raw[:,:,1]-raw[:,:,:3:2].mean(2)).max(1)/20.
    for x in (risk,curvature):
        a = x.clip(0.,1.)[:,None]
        h = np.column_stack([h*(1.-a),h*a])
    np.testing.assert_allclose(h.sum(1),1.)
    return h


def votes(deviation,pair):
    if pair is not None:
        deviation = deviation-pd.Series(deviation).groupby(pair).transform('median').to_numpy()
    return np.column_stack([(deviation/15.).clip(-3.,3.),
                            deviation[:,None]>[-20.,-8.,0.,8.,20.]])


def pool(groups,h,values):
    """Factor the pairwise kernel into weighted support sums. Query rows supply no votes."""
    m = len(values)
    keys = groups[:m]
    source = np.column_stack([np.ones(m),values])
    x = np.column_stack([np.full(len(h),.1),.9*h])
    totals = np.zeros((int(groups.max())+1,x.shape[1],source.shape[1]))
    for j in range(source.shape[1]):
        np.add.at(totals[:,0,j],keys,source[:,j])
        np.add.at(totals[:,1:,j],keys,h[:m]*source[:,[j]])
    response = np.einsum('ij,ijk->ik',x[m:],totals[groups[m:]])
    return response[:,1:]/(5.+response[:,[0]])


def summaries(s):
    output = {}
    offset = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            rows,raw,y,_,_,_ = grid.source.data(site,phase)
            m = len(y)
            cur = raw[m:,:,:3].copy()
            flip = (rows['first'].astype(str)>rows.second.astype(str)).to_numpy()[m:]
            cur[flip] = cur[flip][:,::-1]
            np.testing.assert_array_equal(cur.reshape(-1,6),s[offset:offset+len(cur)])
            offset += len(cur)
            pair,line = codes(rows)
            day = rows.groupby(['line','date']).ngroup().to_numpy()
            assert day.min()>=0
            counts = np.bincount(day[:m],minlength=day.max()+1)[day[m:]]
            output.setdefault('counts',[]).append(counts)
            h = states(raw)
            deviation = y-baseline(raw[:m])
            for mode in ('','uniform','rawpair'):
                value = votes(deviation,None if mode=='rawpair' else pair[:m])
                prob = np.ones((len(rows),1)) if mode=='uniform' else h
                for name,groups in [('line',line),('day',day)]:
                    output.setdefault(mode+name,[]).append(pool(groups,prob,value))
            print(site,phase,len(cur),int((counts>0).sum()),flush=True)
    assert offset==len(s)
    return {k:np.concatenate(v) for k,v in output.items()}


def features(packet,mode):
    prefix = mode if mode in ('uniform','rawpair') else ''
    a,b = packet[prefix+'line'],packet[prefix+'day']
    if mode=='daily':
        return 5.*b
    if mode=='timeless':
        return 5.*a
    both = np.column_stack([a,(b-a)*(packet['counts']>0)[:,None]])
    return 5.*(both[:,[0,6]] if mode=='meanvote' else both)


def issue():
    assert __debug__ and base.digest(Path('docs/systems_growth_bridge_plan.md'))==PLAN
    banks = prior.load(PARENT)
    ids,p,y,w,s,count = training(banks)
    m = len(y)
    z = summaries(s)
    which = np.arange(m)>=len(base.roster('FF','development'))
    np.testing.assert_allclose(w[which].sum(),.5)
    reference = p[:m,4:7].mean(1)
    target = y-reference
    errors = np.column_stack([p[:m,4:7],reference])-y[:,None]
    root = OUT/'issued'
    root.mkdir()
    parameters = dict(ids=ids,**z)
    changes = []
    for mode in MODES:
        f = features(z,mode)
        design_x,b = prior.src.design(p,s,f,w,np.ones((len(s),1),bool),mode)
        parameters['project_'+mode] = b
        train,test = design_x[:m],design_x[m:]
        if mode=='tree':
            tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                   max_iter=140,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,
                   early_stopping=False,random_state=10262)
            tree.fit(train,target,sample_weight=m*w)
            delta = tree.predict(test)
            np.savez(root/'tree.npz',initial=tree._baseline_prediction,
                     **{str(i):branch[0].nodes for i,branch in enumerate(tree._predictors)})
        else:
            if mode=='ridge':
                gram = train.T*w
                beta = np.linalg.solve(gram@train+.03*np.eye(train.shape[1]),gram@target)
            else:
                beta = fit.solve(train,errors,w,which,mode!='pooled')
            parameters['beta_'+mode] = beta
            delta = test@beta
        changes.append(delta)
        print(mode,float(np.mean(abs(delta))),flush=True)
    np.savez(root/'training.npz',**parameters)
    delta = np.column_stack(changes)
    assert delta.shape==(15147,10) and np.isfinite(delta).all()
    duplicate = {}
    i = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        j = i+len(rows)
        values = pred[:,[labels.index('copula998')]]+delta[i:j]
        duplicate[site] = identity(np.column_stack([pred,values]))
        assert not duplicate[site]
        np.savez(root/(site+'.npz'),ids=rows.center.to_numpy(),names=NAMES,values=values,
                 dates=z['counts'][m+i:m+j],donors=count[m+i:m+j],high=s[m+i:m+j,1::3].max(1))
        i = j
    files = {f.name:base.digest(f) for f in sorted(root.glob('*.npz'))}
    record = dict(study=1026,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,roster=base.ROSTER,duplicate=duplicate,numpy=np.__version__)
    path = root/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()
