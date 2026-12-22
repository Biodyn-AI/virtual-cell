"""1003. Replay via observable differences, without importing the forecasting code."""
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import betainc, erf
from scripts import systems_growth_copula_verify as pre

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-signal')
ISSUED = 'e50bf85371cd2a6e1c34c1b5013f1642769f3bb6cbac15a4d225576cdb1a62e3'
PRIOR = '49ce2bc92af0be6bf896b51a5efa6164588e8103044f999dd9b8ad037a4a5262'
NAMES = ['gaussian1003','pooled1003','no_high1003','no_flank1003','no_support1003',
         'independent1003','prior1003','no_bias1003','expectation1003','signal1003']
KEYS = ['all','previous']+['998_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(749,758)]
    for j in range(748,758):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((758,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{748}
    recent = set(range(749,758))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(recent)]


def probabilities(x,n,mode):
    a,b,c,d,e,f = x.T
    shared = {
        'high':np.interp(np.maximum(b,e),[95.,115.],[0.,1.]),
        'level':np.interp(np.minimum(b,e),[30.,90.],[0.,1.]),
        'flank':np.interp(np.maximum(abs(a+c-2*b),abs(d+f-2*e)),[0.,40.],[0.,1.]),
        'support':np.interp(n,[30.,55.],[0.,1.])}
    use = [v for k,v in shared.items() if 'no_'+k!=mode]
    if mode=='pooled':
        return np.ones((len(n),1))
    return np.column_stack([np.prod(sequence,axis=0) for sequence in product(*[(1.-v,v) for v in use])])


def refit(e,w,prob,gaussian):
    centers,covs = [],[]
    for h in prob.T:
        weights = (h+.015)*w
        weights /= weights.sum()
        factors = np.ones(len(w))
        for _ in range(1 if gaussian else 9):
            b = weights*factors
            mu = np.average(e,weights=b,axis=0)
            s = e.T@(e*b[:,None])-np.outer(mu,mu)*sum(b)+np.eye(10)
            r = np.linalg.solve(np.linalg.cholesky(s),(e-mu).T)
            factors = 15./(5.+np.square(r).sum(0))
        centers.append(mu)
        covs.append(s)
    return np.stack(centers),np.stack(covs)


def condition(p,h,mu,s,mode):
    # Regress error in the first measurement on nine observable differences.
    contrast = np.column_stack([-np.ones(9),np.eye(9)])
    normal = mode=='gaussian'
    median,width,likelihood = [],[],[]
    for center,scatter in zip(mu,s,strict=True):
        if mode=='no_bias':
            center = np.zeros(10)
        if mode=='independent':
            scatter = np.diag(np.diag(scatter))
        cov = contrast@scatter@contrast.T
        rhs = contrast@scatter[0]
        slope = np.linalg.solve(cov,rhs)
        residual = (p-center)@contrast.T
        d = np.square(np.linalg.solve(np.linalg.cholesky(cov),residual.T)).sum(0)
        median.append(p[:,0]-center[0]-residual@slope)
        noise = scatter[0,0]-rhs@slope
        width.append(np.full(len(p),noise) if normal else (d+5.)*(noise/14.))
        likelihood.append((np.exp(-.5*d) if normal else (1.+.2*d)**(-7))/np.sqrt(np.linalg.det(cov)))
    med = np.column_stack(median)
    sd = np.sqrt(np.column_stack(width))
    w = h if mode=='prior' else h*np.column_stack(likelihood)
    assert np.all(w.sum(1)>0.)
    posterior = w/w.sum(1,keepdims=True)
    mid = (posterior*med).sum(1)
    if mode=='expectation':
        return mid
    lo,hi = med.min(1),med.max(1)
    for _ in range(47):
        mid = (lo+hi)/2.
        z = (mid[:,None]-med)/sd
        excess = erf(z/np.sqrt(2.)) if normal else np.sign(z)*betainc(.5,7.,z*z/(14.+z*z))
        more = (posterior*excess).sum(1)<0.
        lo[more],hi[~more] = mid[more],mid[~more]
    return mid


def training(files,packets,older):
    rows,votes,n,singles,y = pre.pre.records(packets[2],older)
    split = earlier.linked_folds(rows)
    arms = [votes]
    for linked,packet in ((True,packets[5]),(False,packets[6])):
        with np.load(packet['training.npz']) as fit:
            np.testing.assert_array_equal(rows.center,fit['ids'])
            for k in range(4):
                a,b = (np.flatnonzero(split!=k),np.flatnonzero(split==k)) if linked else earlier.indices(rows,k)
                np.testing.assert_array_equal(a,fit['train'+str(k)])
                np.testing.assert_array_equal(b,fit['validation'+str(k)])
                train,test = rows.iloc[a],rows.iloc[b]
                assert set(train.pair).isdisjoint(test.pair)
                assert set(zip(train.site,train.experiment,train.plate)).isdisjoint(
                                zip(test.site,test.experiment,test.plate))
            arms.append(np.vstack([fit['pred'][:len(y)],fit['receiving'].mean(axis=0)]))
    p = np.column_stack(arms)
    with np.load(packets[1]['training.npz']) as prior:
        v.near(p,prior['p'])
    readings,counts = [],[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            with np.load(packets[0][site+'_'+phase+'.npz']) as a:
                raw = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center')
                roster = pd.read_csv(v.original('nci_unmeasured_issued',phase+'/'+site+'_roster.csv.gz'))
                np.testing.assert_array_equal(a['ids'],roster.center)
                query = raw.loc[roster.center]
                u = query[['a0','a1','a2','b0','b1','b2']].to_numpy(dtype=float)
                swap = query['first'].astype(str)>query.second.astype(str)
                u[swap] = u[swap][:,[3,4,5,0,1,2]]
                np.testing.assert_array_equal(a['singles'],u)
                readings.append(u)
                counts.extend(a['donors'])
    x = np.vstack(readings)
    np.testing.assert_array_equal(n,counts)
    np.testing.assert_array_equal(singles,np.sort(x[:,[1,4]],axis=1))
    w = 1./rows.groupby(['site','pair']).pair.transform(len).to_numpy()
    for site in ('FF','FG'):
        mask = rows.site==site
        w[mask] *= .5/w[mask].sum()
    m = len(y)
    summary,cache,outputs = {},{},[]
    with np.load(files['training.npz']) as issued:
        np.testing.assert_array_equal(rows.center,issued['ids'])
        for name in NAMES:
            mode = name[:-4]
            key = mode if name in NAMES[:5] else 'full'
            h = probabilities(x,n,mode)
            if key not in cache:
                b,s = refit(p[:m]-y[:,None],w,h[:m],mode=='gaussian')
                summary[key] = dict(location_gap=v.near(b,issued['mean_'+key]),
                                    scatter_gap=v.near(s,issued['scatter_'+key]))
                cache[key] = (b,s)
            outputs.append(condition(p[m:],h[m:],*cache[key],mode))
            print('Reconstructed',name,flush=True)
    return summary,np.column_stack(outputs),np.c_[n[m:],singles[m:,1]]


def forecast(rows,labels,p,file,values,details):
    n,high = details.T
    with np.load(file) as predictions:
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(n,predictions['donors'])
        np.testing.assert_array_equal(high,predictions['high'])
        assert predictions['names'].tolist()==NAMES
        gap = v.near(values,predictions['values'])
        estimates = predictions['values']
    check = dict(gap=gap,absolute_change=float(np.mean(abs(estimates[:,-1]-p[:,labels.index('copula998')]))))
    return np.column_stack([p,estimates]),high>110.,check


def panel_check(old,saved,report,tags,w,points,best,labels,bank,coverage):
    names,members,groups = bank
    keys = KEYS
    picks = saved['winners']
    assert len(names)==len(points) and saved['names'].tolist()==names
    point_gap = v.near(points,saved['mae'])
    prior_gap = v.near(old['mae'],points[:len(old['mae'])])
    assert old['names'].tolist()==names[:len(old['mae'])]
    assert tags==saved['omissions'].tolist() and len(w)==len(picks)
    fixed_keys = ['previous_winner','expanded_winner']
    fixed = picks[0,[1,0]].tolist()
    for study in [992,988,984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('winner'+str(study) if study in (992,988) else 'previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['endpoint','leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['linear979+uncorrected979','old231.dose_ordered+geometry951','pair891+pool933',
                                         'no_noise897+raw906',coverage])
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*earlier.GRID,*labels[663:-1]]
    fixed_keys += individual
    fixed.extend(names.index(k) for k in individual)
    all_keys = keys+fixed_keys
    assert all_keys==list(report['groups'])==saved['groups'].tolist()
    assert len(groups)==len(keys)==best.shape[1]
    return point_gap,prior_gap,fixed,all_keys


def leader_change(gains,nd):
    # Descriptive only. Hold the expanded point leader fixed on all draws.
    delta = gains[:,0]-gains[:,1]
    return dict(point=float(delta[0]),worst=float(delta[1:nd].min()),
                nonpositive=int((delta[1:nd]<=0.).sum()),
                interval=np.quantile(delta[nd:],[.0125,.9875]).tolist())


def recheck(frame,y,p,labels,saved,prior,report,w,points,best,bank,tags,third,coverage,shared):
    names,members,groups = bank
    point_gap,prior_gap,fixed,keys = panel_check(prior,saved,report,tags,w,points,best,labels,
                                              bank,coverage)
    nd = len(tags)
    def errors(ids):
        return np.column_stack([np.abs(p[:,members[i]].mean(1)-y) for i in ids])
    error = errors(fixed+[-1])
    short = w@error
    gains = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(gains,saved['gains'])
    additional = {}
    for i in range(0,len(shared),100):
        batch = shared[i:i+100]
        delta = best[:,[1]]-w@(errors(batch)-error[:,[-1]])
        for j,index in enumerate(batch):
            additional[names[index]] = dict(mae=points[index],**v.descriptive(delta[:,j],nd))
    long = np.vstack([b@error for b in v.sampling(frame,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    long_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==len(w)-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(y) and report['pairs']==frame.pair.nunique()
    assert report['rank']==1+int((saved['mae'][:-1]<saved['mae'][-1]).sum())
    v.near(report['mae'],points[-1])
    for j,(k,i) in enumerate(zip(keys,[*saved['winners'][0],*fixed],strict=True)):
        info = report['groups'][k]
        assert info['winner']==names[i]
        v.near([info['mae'],info['gain'],info['pct'],info['worst_deletion']],
               [points[i],gains[0,j],100*gains[0,j]/points[i],gains[1:nd,j].min()])
        assert info['negative']==int((saved['gains'][1:nd,j]<=0.).sum())
        v.limits(info['ci'],gains[nd:,j])
        if j>=len(groups):
            v.limits(info['fixed_ci'],contrast[:,j-len(groups)])
    result = dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=long_gap,
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional,
                  posthoc=leader_change(gains[:,[keys.index('previous'),keys.index('expanded_winner')]],nd))
    return result


def replay(key,frame,y,p,labels,scores,previous,coverage,chosen,bank,shared):
    file = key+'.npz'
    with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
        current = dict(z)
    with np.load(v.checked(pre.OUT/'scores'/file,previous['files'][file])) as z:
        legacy = dict(z)
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(frame,third)
    nd = len(tags)
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    count = nd
    for b in v.sampling(frame,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    assert tags==legacy['omissions'].tolist()
    names,members,groups = bank
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,748)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)


    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    losses = dict(nominee=abs(y-p[:,-1]),prior=abs(y-p[:,prior_winner].mean(1)),
                  copula=abs(y-p[:,labels.index('copula998')]),
                  pooled=abs(y-p[:,labels.index('pooled1003')]))
    parts = {}
    for mask,label in [(~chosen,'ordinary'),(chosen,'high')]:
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('copula',names.index('copula998')),
                    ('pooled',names.index('pooled1003'))]:
        v.near(sum(item[k] for item in parts.values()),points[index])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','5b835cce25d0623a8c74668302142ab8df7b366a63b09b103b7525fec427abe8')
    review = json.loads(v.checked(root/'verification.json',
          'aab72bfa819a3a99cc67ea484e68bb1f4eb8c241aea43ffd1d73eb1d9cf64a2a').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==1003 and scores['issued']==issue_pin
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_signal.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_signal_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_signal_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:90422]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=1003,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',pre.pre.OUT/'issued',pre.pre.pre.OUT/'issued',pre.pre.pre.pre.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    summary,delta,counts = training(outputs,packets,older)
    record['training'] = summary
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[7])
        for files in reversed(packets[:7]):
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        segment = slice(0,11187) if site=='FF' else slice(11187,None)
        n = counts[segment]
        p,chosen,check = forecast(rows,labels,p,outputs[file],delta[segment],n)
        record['forecasts'][site] = check
        labels.extend(NAMES)
        bank = registry(labels)
        record['shared'] = [bank[0][i] for i in shared]
        coverage = 'pair891+pool933' if np.median(n[:,0])>=30 else 'old231.dose_ordered+geometry951'
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            record['panels'][key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,
                                          previous,coverage,chosen[keep],bank,shared)
    terms = ['matched','copula998',*NAMES[:-1]]
    for view in ('date','single','multiple'):
        passed = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_'+view]['groups'][k] for s in ('FG','FF')))
                  for k in ('all',*terms)}
        passed['attribution'] = all(passed[k] for k in terms)
        assert passed==scores['passed'][view]
    record['passed'] = scores['passed']
    target = OUT/'verification.json'
    with target.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
