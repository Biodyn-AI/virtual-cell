"""1016. Predict a curve on a withheld date from exchangeable repeat observations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr, softmax
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from scripts import systems_growth_repeats_data as d

GATE = 'defa6e8d5fd44112361b5c0f2e8952f6a2a8521883dd604f3ed12e67b415339a'
OUT = d.OUT/'issued'
NAMES = ['raw','flanks','others','median','heuristic392','population','frequency',
         'linear','boost','middle_boost','one','middle','diagonal','A_only','H_only','repeat1016']


def statistics(x,group):
    _,index,n = np.unique(group,return_inverse=True,return_counts=True)
    total = np.zeros((len(n),x.shape[1]))
    squares = np.zeros((len(n),x.shape[1],x.shape[1]))
    np.add.at(total,index,x)
    np.add.at(squares,index,x[:,:,None]*x[:,None,:])
    return n,total,squares


def posterior(n,s,r,state):
    """Gaussian integral over the persistent mean given date sufficient statistics."""
    mass,m,v,w = state
    counts,ix = np.unique(n,return_inverse=True)
    q,j = np.linalg.inv(v),np.linalg.inv(w)
    prior = np.einsum('kd,kde->ke',m,q)
    info = prior+np.einsum('nd,kde->nke',s,j)
    precision = q+counts[:,None,None,None]*j
    cov = np.linalg.inv(precision)[ix]
    loc = np.einsum('nkd,nkde->nke',info,cov)
    cost = n[:,None]*np.linalg.slogdet(w)[1]+np.linalg.slogdet(v)[1]+np.linalg.slogdet(precision)[1][ix]
    cost += np.einsum('nde,kde->nk',r,j)+(prior*m).sum(1)-(info*loc).sum(2)
    return softmax(np.log(mass)-.5*cost,axis=1),loc,cov


def fit(n,s,r,k,diag):
    mid = s.shape[1]//2
    average = s/n[:,None]
    groups = np.array_split(np.argsort(average[:,mid],kind='stable'),k)
    eye = np.eye(s.shape[1])
    def regularize(matrices):
        a = np.array(matrices)
        return (a*eye if diag else a)+.005*eye
    location = np.stack([average[i].mean(0) for i in groups])
    v = regularize([(average[i]-mu).T@(average[i]-mu)/len(i) for i,mu in zip(groups,location)])
    scatter = r-s[:,:,None]*average[:,None,:]
    w = regularize([scatter[i].sum(0)/(n[i]-1).sum() for i in groups])
    mass = np.array([len(i) for i in groups])/len(n)
    for _ in range(30):
        z,mu,c = posterior(n,s,r,(mass,location,v,w))
        size = z.sum(0)
        mass = size/len(n)
        assert mass.min()>0.
        location = (mu*z[:,:,None]).sum(0)/size[:,None]
        # Include posterior uncertainty in both covariance updates.
        centered = mu-location
        spread = c+centered[:,:,:,None]*centered[:,:,None,:]
        v = regularize(np.einsum('nk,nkde->kde',z,spread)/size[:,None,None])
        within = mu-average[:,None,:]
        noise = c+within[:,:,:,None]*within[:,:,None,:]
        a = np.einsum('nk,nde->kde',z,scatter)+np.einsum('nk,nkde->kde',z*n[:,None],noise)
        w = regularize(a/(n@z)[:,None,None])
    return mass,location,v,w


def predict(n,s,r,state):
    mass,mu,c = posterior(n,s,r,state)
    mid = s.shape[1]//2
    loc = mu[:,:,mid]
    sd = np.sqrt((c+state[-1])[:,:,mid,mid])
    lo,hi = loc.min(1),loc.max(1)
    for _ in range(48):
        center = (lo+hi)*.5
        below = (mass*ndtr((center[:,None]-loc)/sd)).sum(1)<.5
        lo,hi = np.where(below,center,lo),np.where(below,hi,center)
    event = (mass*ndtr((loc-np.arcsinh(.4))/sd)).sum(1)
    return np.column_stack([100.+25.*np.sinh((lo+hi)*.5),event])


def history(t,x,i,j):
    """For each A/B pair expose only dates other than A and B in H."""
    valid = t[t.hide==0]
    groups = valid.groupby('g').groups
    g = t.g.to_numpy()
    count = np.empty(len(i),int)
    median = x[i].copy()
    mad = np.zeros_like(median)
    for k,(a,b) in enumerate(zip(i,j,strict=True)):
        index = groups[g[a]].to_numpy()
        past = x[index[(index!=a)&(index!=b)]]
        count[k] = len(past)
        if len(past):
            median[k] = np.median(past,0)
            mad[k] = np.median(abs(past-median[k]),0)
    return count,median,mad


def design(t,x,i,j):
    n,med,mad = history(t,x,i,j)
    a = x[i]
    difference = a-med
    middle = difference[:,1]
    level = np.clip(difference[:,[0,2]].mean(1),np.minimum(middle,0.),np.maximum(middle,0.))
    reliability = n/(n+3.)/(1.+(mad[:,1]/12.)**2)
    change = reliability*(middle-.5*level)
    full = np.column_stack([a,med,mad,difference,np.log1p(n),change])
    return full,full[:,[1,4,7,10,12]],a[:,1]-change


def conventional(x,history,train,evals,y,g,states):
    full,small,adjusted = evals
    med,counts,events = history
    median = np.array([med[k] for k in g])
    prob = np.array([(events[k]+1.)/(counts[k]+2.) for k in g])
    fixed = np.stack([x[:,1],x[:,[0,2]].mean(1),full[:,4],median,adjusted],1)
    votes = [np.stack([fixed,(fixed>110.).astype(float)],2)]
    tx,tm,w = train
    order = np.argsort(y)
    baseline = y[order[np.searchsorted(np.cumsum(w[order]),w.sum()/2.)]]
    rate = np.average(y>110.,weights=w)
    votes.append(np.stack([np.tile([baseline,rate],(len(x),1)),np.c_[median,prob]],axis=1))
    mean,sd = tx.mean(0),tx.std(0).clip(min=1.)
    states['mean'],states['sd'] = mean,sd
    for name,u,v in [('linear',(tx-mean)/sd,(full-mean)/sd),('boost',tx,full),('middle_boost',tm,small)]:
        options = dict(learning_rate=.06,max_iter=100,max_leaf_nodes=15,min_samples_leaf=60,
                       l2_regularization=2.,early_stopping=False,random_state=1016)
        pair = ([Ridge(alpha=10.),LogisticRegression(C=1.,max_iter=1000,tol=1.e-9)] if name=='linear' else
                [HistGradientBoostingRegressor(loss='absolute_error',**options),
                 HistGradientBoostingClassifier(loss='log_loss',**options)])
        predictions = []
        for k,model in enumerate(pair):
            model.fit(u,y if k==0 else y>110.,sample_weight=w)
            output = model.predict(v) if k==0 else model.predict_proba(v)[:,1]
            predictions.append(output)
            label = name+str(k)
            if name=='linear':
                states[label] = np.r_[np.ravel(model.intercept_),model.coef_.ravel()]
            else:
                states[label] = model._baseline_prediction
                for j,tree in enumerate(model._predictors):
                    states[label+'_'+str(j)] = tree[0].nodes
        votes.append(np.column_stack(predictions)[:,None])
    return np.concatenate(votes,axis=1)


def issue(site,t):
    i,j = d.matches(t,True)
    a,b = d.matches(t,False)
    x = t[d.READ].to_numpy(dtype=float)
    h = np.arcsinh((x-100.)/25.)
    visible = t[t.hide==0].assign(event=lambda z:z.x1>110.)
    by = visible.groupby('g')
    actual = by.x1.median(),by.size(),by.event.sum()
    design_train = design(t,x,a,b)
    design_test = design(t,x,i,j)
    g = t.g.to_numpy()
    folds = t.fold.to_numpy()
    n,s,r = statistics(h[visible.index],visible.g)
    index = np.searchsorted(np.unique(visible.g),g[i])
    bank = np.full((len(i),len(NAMES),2),np.nan)
    for k in range(4):
        train = folds[a]!=k
        test = folds[i]==k
        assert np.all(folds[b[train]]!=k) and np.all(folds[j[test]]==k)
        assert set(t.drug.iloc[a[train]]).isdisjoint(t.drug.iloc[i[test]])
        assert set(t.day.iloc[a[train]]).isdisjoint(t.day.iloc[j[test]])
        states = dict(training=a[train],partners=b[train],checking=i[test])
        _,inverse,freq = np.unique(g[a[train]],return_inverse=True,return_counts=True)
        w = 1./freq[inverse]
        w /= w.mean()
        fast = conventional(x[i[test]],actual,(*[u[train] for u in design_train[:2]],w),
                            [u[test] for u in design_test],x[b[train],1],g[i[test]],states)
        fit_stats = statistics(h[a[train]],g[a[train]])
        query = [z[index[test]] for z in (n,s,r)]
        forecasts = []
        for name in ('one','middle','diagonal','full'):
            count,total,products = fit_stats
            cnt,sum_z,second = query
            if name=='middle':
                total,products = total[:,1:2],products[:,1:2,1:2]
                sum_z,second = sum_z[:,1:2],second[:,1:2,1:2]
            params = fit(count,total,products,1 if name=='one' else 5,name=='diagonal')
            for label,p in zip(('mass','location','between','within'),params):
                states[name+'_'+label] = p
            if name=='full':
                q = h[i[test]]
                outer = q[:,:,None]*q[:,None,:]
                forecasts.append(predict(np.ones(len(q)),q,outer,params))
                forecasts.append(predict(cnt-1,sum_z-q,second-outer,params))
            forecasts.append(predict(cnt,sum_z,second,params))
        bank[test] = np.concatenate([fast,np.stack(forecasts,axis=1)],1)
        np.savez(OUT/f'{site}_{k}.npz',**states)
        print(site,k,len(w),int(test.sum()),flush=True)
    assert np.isfinite(bank).all() and (bank[:,:,1]>=-1.e-12).all() and (bank[:,:,1]<=1.+1.e-12).all()
    np.savez(OUT/(site+'.npz'),A=i,B=j,names=NAMES,bank=bank)


def main():
    assert __debug__ and d.digest(d.OUT/'support.json')==GATE
    gate = json.loads((d.OUT/'support.json').read_text())
    assert gate['script']==d.digest(Path(d.__file__))
    assert gate['plan']==d.PLAN==d.digest(Path('docs/systems_growth_repeats_plan.md'))
    assert all(v['design']['eligible'] for v in gate['sites'].values())
    OUT.mkdir()
    for site in ('FF','FG'):
        file = site+'_visible.csv.gz'
        assert d.digest(d.OUT/file)==gate['files'][file]
        t = pd.read_csv(d.OUT/file,dtype={'drug':str,'date':str,'day':str},float_precision='round_trip')
        assert t.loc[t.hide==1,d.READ].isna().all().all()
        assert t.loc[t.hide==0,d.READ].notna().all().all()
        issue(site,t)
    files = {f.name:d.digest(f) for f in sorted(OUT.glob('*.npz'))}
    d.write(OUT/'issued.json',dict(study=1016,plan=d.PLAN,support=GATE,code=d.digest(Path(__file__)),
                                 names=NAMES,files=files))


if __name__=='__main__':
    main()
