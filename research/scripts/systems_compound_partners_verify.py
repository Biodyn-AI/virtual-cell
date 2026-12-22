"""1006. Reconstruct the forecasts with dense sample-by-count covariance matrices."""
import json
import sys
import numpy as np
from scipy.linalg import solve
from scripts import systems_compound_partners as model
from scripts import systems_compound_transport_verify as audit
from scripts.systems_compound_transport_verify import (original,CORE,SITES,EXTRA,simplex,checked,
    near,read,aggregate,resampling,bounds,DRAWS,compare_record)

HOME = model.HOME
MODES = ['none','reverse','constant','unlinked','tumors','fixed','linear','joint']
NEW = ['partners1006/'+name for name in MODES[:-1]]+['partners1006']
LABELS = [*audit.LABELS,*NEW]
GROUPS = {'field':range(60),'older':range(53),'kriging':range(46),'before':range(38),
          'controls':range(53,60)}
PARENT = '74155fdf218a7ceb57625b0477084dc56ad1ad23208969f0b3f1252d94abc827'


def reconstruct(d,profiles,target):
    n = len(d)
    output = profiles[target][:,1:]
    width = output.shape[1]
    person = np.concatenate([d,np.unique(d)])
    available = output.sum(1)>0
    positive_ref = set(person[n:][available[n:]])
    available[:n] &= np.isin(d,list(positive_ref))
    q = np.full((n,len(MODES),width),np.nan)
    dist = np.zeros((len(person),len(person)))
    same = []
    for j,z in enumerate(profiles):
        if j==target:
            continue
        labeled = z[:,1:]
        u = labeled.sum(1,keepdims=True)
        for A,weight in [(z**.5,1.),((labeled/(u+.02))**.5,.35),(np.log(.02+u),.18)]:
            dist += weight**2*((A[:,None]-A[None])**2).sum(-1)
        if z.shape[1]==width+1:
            same.append((labeled-labeled.mean(1,keepdims=True))/(u+.02))
    dist /= len(profiles)-1
    index = np.arange(len(person)*width).reshape(len(person),width)
    for k,mode in enumerate(MODES):
        K = np.full(dist.shape,2.)
        if mode!='linear':
            K += .25*np.exp(-dist/.05)+.75*np.exp(-dist/.5)
        if mode!='unlinked':
            link = .2 if mode=='constant' else .2*np.exp(-dist/.25)
            K += link*(person[None,:]==person[:,None])
        V = np.kron(K,np.eye(width))
        if mode!='none':
            for other in same:
                counts = other[:,::-1] if mode=='reverse' else other
                V += 9*np.outer(counts,counts)
        for owner in set(d):
            test = np.flatnonzero(d==owner)
            retained = np.r_[d!=owner,np.full(len(person)-n,mode!='tumors')]
            train = np.flatnonzero(available & retained)
            assert len(train)>0 and not np.isin(test,train).any()
            measured = output[train]
            size = measured.sum(1)
            noise = np.ones(len(train))*.12 if mode=='fixed' else .055+.003/size
            t = index[train].ravel()
            block = V[np.ix_(t,t)]+np.diag(np.repeat(noise,width))
            cross = V[np.ix_(t,index[test].ravel())]
            weights = solve(block,cross,assume_a='pos')
            observed = (measured/size[:,None]).ravel()
            q[test,k] = (1./width+weights.T@(observed-1./width)).reshape(len(test),width)
    assert np.isfinite(q).all()
    return simplex(q),available[:n]


def contrast(site,key,idx,labels,n,values,freq,checks,omissions):
    rival = np.min(values[:,idx],axis=1)
    winner = min(idx,key=lambda j:values[0,j])
    pred = values[:,-1]
    modes = [('sample',size,slice(1+n,1+n+size),None) for size in DRAWS]
    if n==8 and key in GROUPS:
        modes.append(('exact',len(freq),slice(-len(freq),None),freq))
    assert len(omissions)==n and len(checks)==3*len(modes)
    gap,signs = 0.,[]
    prefix = dict(site=site,endpoint='TV',comparison=key)
    for i,rec in enumerate(omissions):
        a,b = rival[i+1],pred[i+1]
        gap = max(gap,compare_record(rec,dict(**prefix,omitted=i,loss=b,best=a,gain=a-b,
                                             gain02=.98*a-b,gain05=.95*a-b)))
    for k,(method,size,ix,count) in enumerate(modes):
        for j,margin in enumerate((0.,.02,.05)):
            delta = rival-pred-margin*rival
            trial = delta[ix]
            base = rival[ix]
            info = bounds(trial,count)
            pct = bounds(trial,count,base)
            worst = np.min(delta[1:1+n])
            record = dict(**prefix,method=method,draws=size,margin=margin,donors=n,
                    winner=labels[winner],competitors=len(idx),loss=pred[0],rival_loss=rival[0],
                    gain=delta[0],gain_pct=100*delta[0]/rival[0] if rival[0]>0 else None,
                    zero_draws=int(np.count_nonzero(base==0)),min_omit=worst,
                    **info,**{label+'_pct':v for label,v in pct.items()})
            gap = max(gap,compare_record(checks[3*k+j],record))
            if not j:
                signs.append([bool(min(delta[0],info['lower975'],worst)>0),bool(info['upper975']<0)])
    return gap,dict(positive=all(z[0] for z in signs),negative=any(z[1] for z in signs))


def older(site,rows,labels,valid,profiles):
    first = audit.older(site,rows,labels,valid)
    pin = read(audit.HOME/'issued.json',PARENT)['sites'][site]['file']
    with np.load(checked(audit.HOME/(site+'_pred.npz'),pin)) as archive:
        np.testing.assert_array_equal(archive['rows'],rows)
        np.testing.assert_array_equal(archive['valid'],valid)
        assert archive['names'].tolist()==audit.NEW and archive['compounds'].tolist()==labels
        counts = np.zeros((len(rows),len(labels),5))
        for j,z in enumerate(profiles):
            counts[:,j,:z.shape[1]-1] = z[:len(rows),1:]
        delta = archive['pred']*counts.sum(-1)[:,:,None,None]-counts[:,:,None,:]
        last = abs(delta).sum(-1)*valid[:,:,None]/2.
    return np.concatenate([first,last],axis=2)


def panel(site,issued,scored):
    d,rows,profiles = original(site)
    labels = CORE+EXTRA[site]
    n = len(np.unique(d))
    assert (len(d),n)==dict(Michigan=(15,8),Texas=(83,56),Kidney=(114,39))[site]
    new = np.zeros((len(d),len(labels),len(NEW),5))
    valid = np.empty((len(d),len(labels)),bool)
    loss = np.zeros(new.shape[:-1])
    for j,z in enumerate(profiles):
        observed = z[:len(d),1:]
        predicted,valid[:,j] = reconstruct(d,profiles,j)
        new[:,j,:,:predicted.shape[-1]] = predicted
        # The positive part equals half the L1 distance for matched total mass.
        mass = observed.sum(1)
        err = predicted*mass[:,None,None]-observed[:,None,:]
        loss[:,j] = np.maximum(0.,err).sum(2)*valid[:,j,None]
    assert (int(valid.sum()),n,len(d))==(issued['eligible'],issued['people'],issued['n'])
    with np.load(checked(HOME/(site+'_pred.npz'),issued['file'])) as f:
        assert f['names'].tolist()==NEW and f['compounds'].tolist()==labels
        np.testing.assert_array_equal(f['rows'],rows)
        np.testing.assert_array_equal(f['valid'],valid)
        pred_gap = near(new,f['pred'])
    combined = np.concatenate([older(site,rows,labels,valid,profiles),loss],axis=2)
    assert combined.shape==(len(d),len(labels),61) and not combined[~valid].any()
    assert np.isfinite(combined).all() and combined.min()>=0 and combined.max()<1.+1.e-12
    w,freq = resampling(n)
    audit = dict(prediction=pred_gap,rosters={})
    with np.load(checked(HOME/(site+'_scores.npz'),scored['file'])) as f:
        assert f['labels'].tolist()==LABELS and len(set(LABELS))==61
        audit['loss'] = near(f['loss'],combined)
        for roster in ('shared','all'):
            mask = valid.copy()
            if roster=='shared':
                mask[:,6:] = False
            donors = aggregate(d,combined,mask)
            donor_gap = near(donors,f[roster])
            values = np.einsum('ij,jk->ik',w,donors)
            stored = scored['rosters'][roster]
            rivals = {name:[k] for k,name in enumerate(LABELS[:-1])}
            rivals.update(GROUPS)
            assert set(rivals)=={r['comparison'] for r in stored['checks']}=={
                r['comparison'] for r in stored['omissions']}
            maximum = 0.
            signs = {}
            for name,ids in rivals.items():
                checks,drops = ([r for r in stored[k] if r['comparison']==name]
                                for k in ('checks','omissions'))
                error,flags = contrast(site,name,ids,LABELS,n,values,freq,checks,drops)
                maximum = max(maximum,error)
                if name in GROUPS:
                    signs[name] = flags
            audit['rosters'][roster] = dict(donor_gap=donor_gap,contrast_gap=float(maximum),
                     groups=signs,valid=int(mask.sum()),checks=len(stored['checks']),
                     omissions=len(stored['omissions']))
    return audit


def run(score,review):
    assert __debug__
    receipt = read(HOME/'scores.json',score)
    issue = read(HOME/'issued.json',receipt['issue'])
    for role,pin in [('frozen',issue['lock']),('assessment',receipt['assessment']),('review',review)]:
        model.check(role,pin)
    assert issue['study']==receipt['study']==1006
    assert issue['plan']==model.PLAN and issue['names']==NEW and issue['prior']==PARENT
    assert receipt['parent']=='1c2ee4fc1475eaf6ab3ccab77cde421630cc49892126a0481eb928a0f43b9bb3'
    assert set(receipt['sites'])==set(issue['sites'])==set(SITES)
    results = {}
    for site in SITES:
        results[site] = panel(site,issue['sites'][site],receipt['sites'][site])
        print(site,results[site],flush=True)
    passes = {}
    for key in ('shared','all'):
        flags = [results[s]['rosters'][key]['groups']['field'] for s in SITES]
        passes[key] = (flags[0]['positive'] and any(t['positive'] for t in flags[1:])
                       and not any(t['negative'] for t in flags))
    assert receipt['passes']==passes
    assert read(HOME/'scores.json',score)==receipt
    model.check('review',review)
    path = HOME/'verification.json'
    with path.open('x') as out:
        json.dump(dict(study=1006,score=score,review=review,issue=receipt['issue'],
                       sites=results,passes=passes,both=all(passes.values())),out,indent=2,allow_nan=False)
        out.write('\n')
    print('Verified',model.b.digest(path))


if __name__=='__main__':
    run(*sys.argv[1:])
