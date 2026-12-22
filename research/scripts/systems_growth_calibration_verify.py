"""992. Check the conditional survival fit, medians, endpoint choices and all panel scores."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scripts import systems_growth_thinning_verify as pre

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-calibration')
ISSUED = '116f4079380fb2ec5c6385202f920bc3e33f23a272aa440379ff1d155c76988d'
PRIOR = 'ea6e2b3c5ee602623502403d2e18b451a71ca1ac6e9c059b770d6dcab5a3be30'
NAMES = ['cdf992','constant992','no_singles992','no_support992','no_spread992',
         'linked_only992','midpoint992','peers992','linear992','calibration992']
KEYS = ['all','previous']+['988_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(729,738)]
    for j in range(728,738):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((738,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{728}
    recent = set(range(729,738))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(recent)]


def calibration(p,z,y,w,beta,linear):
    # Differentiate one question at a time using a signed response likelihood.
    assert beta.shape==(z.shape[1],1+p.shape[1]) and (beta[:,1:]>=0.).all()
    loss = .001*np.sum(beta**2)
    derivative = .002*beta
    for distance in (0,-4,4,-10,10,-20,20):
        boundary = np.quantile(p,.5,axis=1)+distance
        vote = (p-boundary[:,None])*.1
        if not linear:
            vote = np.arcsinh(vote)
        vote = np.column_stack([np.ones(len(y)),vote])
        value = (z*(vote@beta.T)).sum(axis=1)-distance*.01
        sign = np.where(y>boundary,1.,-1.)
        loss += w@np.logaddexp(0.,-sign*value)/7
        derivative -= z.T@((w*sign*expit(-sign*value)/7)[:,None]*vote)
    projected = beta-derivative
    projected[:,1:] = np.maximum(0.,projected[:,1:])
    residual = float(np.max(abs(projected-beta)))
    assert residual<1.e-5
    return dict(loss=float(loss),stationarity=residual)


def center(p,z,beta,linear):
    # Independent safeguarded Newton steps on a wider initial bracket.
    shift = z@beta[:,0]
    slopes = z@beta[:,1:]
    m = np.quantile(p,.5,axis=1)
    left = p.min(axis=1)-100.*abs(shift)-2.
    right = p.max(axis=1)+100.*abs(shift)+2.
    t = m
    for _ in range(80):
        q = (p-t[:,None])/10.
        change = np.ones_like(q) if linear else 1./np.hypot(1.,q)
        offset = q if linear else np.arcsinh(q)
        residual = shift+(offset*slopes).sum(axis=1)+.01*(m-t)
        if abs(residual).max()<2.e-13:
            return t
        next_t = t+residual/(.01+.1*(change*slopes).sum(axis=1))
        left = np.where(residual>0.,t,left)
        right = np.where(residual<0.,t,right)
        t = np.where((next_t>=left)&(next_t<=right),next_t,(left+right)/2.)
    raise ArithmeticError('Conditional median did not converge')


def branch(a,b,value):
    return np.select([np.equal(value,a),np.equal(value,b)],[0,1],default=2)


def records(history,models):
    directory = v.OLD/('nci_replicates_historical_'+earlier.FEATURE[:12])/'data'
    ledger = v.checked(directory/'historical.sha256',earlier.FEATURE)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    folder,meta = next((f,m) for f,m in models if m['study']==891)
    rows,heads,counts,singles,outcomes = [],[],[],[],[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            src = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center',drop=False)
            key = site+'_'+phase+'.npz'
            table = pd.read_csv(v.original('nci_unmeasured_issued',phase+'/'+site+'_roster.csv.gz')).assign(site=site)
            item = '2026-12-17-nci-replicates/'+key
            with np.load(v.checked(directory/item,pins[item])) as a, np.load(history[key]) as h, \
                    np.load(v.checked(folder/key,meta['files'][key])) as f:
                for packet in (a,h,f):
                    np.testing.assert_array_equal(packet['ids'],table.center)
                query,support = src.loc[table.center],src.loc[f['support']]
                with np.load(v.original('nci_unmeasured_issued',phase+'/'+site+'_inputs.npz')) as x:
                    np.testing.assert_array_equal(x['training_ids'],support.center)
                assert not support.newplate.any()
                for cols in [['line','pair'],['experiment','plate']]:
                    assert set(map(tuple,support[cols].values)).isdisjoint(map(tuple,query[cols].values))
                wells = ['center']+['r'+str(j) for j in range(8)]
                assert set(support[wells].values.ravel()).isdisjoint(query[wells].values.ravel())
                if phase=='development':
                    np.testing.assert_array_equal(a['y'],query.response)
                    outcomes.extend(a['y'])
                    rows.append(table)
                else:
                    assert 'y' not in a and query.response.isna().all()
                def address(r):
                    flip = r['first'].astype(str)>r.second.astype(str)
                    return pd.MultiIndex.from_arrays([r.pair,np.where(flip,r.dose_b,r.dose_a),
                                                      np.where(flip,r.dose_a,r.dose_b)])
                indexed = pd.Series(support.line.to_numpy(),index=address(support))
                donors = indexed.groupby(level=[0,1,2]).nunique().reindex(address(query),fill_value=0)
                np.testing.assert_array_equal(donors,h['donors'])
                heads.append(np.column_stack([a['starts'].T,f['full'][:,0],f['pair'][:,0]]))
                singles.append(np.sort(query[['a1','b1']].to_numpy(),axis=1))
                counts.extend(donors)
    return pd.concat(rows,ignore_index=True),np.vstack(heads),np.array(counts),np.vstack(singles),np.array(outcomes)


def training(files,packets,older,record):
    rows,votes,n,singles,y = records(packets[0],older)
    split = earlier.linked_folds(rows)
    arms = [votes]
    for linked,packet in ((True,packets[3]),(False,packets[4])):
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
    z = np.column_stack([np.ones(len(n)),(100.-singles[:,0])/50.,(singles[:,1]-100.)/15.,
                         n/60.,abs(votes[:,0]-votes[:,1])/10.,
                         (arms[1].max(axis=1)-arms[1].min(axis=1))/10.]).clip(0.,1.)
    w = 1./rows.groupby(['site','pair']).pair.transform(len).to_numpy()
    for site in ('FF','FG'):
        mask = rows.site==site
        w[mask] *= .5/w[mask].sum()
    checks,roots = {},[]
    with np.load(files['training.npz']) as fitted:
        np.testing.assert_array_equal(rows.center,fitted['ids'])
        np.testing.assert_array_equal(z,fitted['z'])
        v.near(p,fitted['p'])
        use = dict(full=range(6),constant=[0],no_singles=[0,3,4,5],no_support=[0,1,2,4,5],
                   no_spread=[0,1,2,3],linked_only=range(6),linear=range(6))
        for mode,columns in use.items():
            forecasts = p[:,:7] if mode=='linked_only' else p
            factors = z[:,columns]
            beta = fitted[mode]
            linear = mode=='linear'
            audit = calibration(forecasts[:len(y)],factors[:len(y)],y,w,beta,linear)
            v.near(audit['loss'],record[mode]['objective'])
            v.near(audit['stationarity'],record[mode]['stationarity'])
            checks[mode] = audit
            roots.append(center(forecasts[len(y):],factors[len(y):],beta,linear))
    return checks,np.array(roots).T,p[len(y):],n[len(y):]


def forecast(rows,labels,p,file,roots,committee,donors):
    def take(name):
        return p[:,labels.index(name)]
    experts = ['direct891','direct_pair891','core974L','grid974L','boost974L','core974','grid974','boost974']
    v.near(committee[:,2:],np.column_stack([take(k) for k in experts]))
    a = take('low979')
    b = .5*(take('linear979')+take('uncorrected979'))
    peers = a+.375*(take('communicating')-take('disconnected'))
    def clip(x,start=a):
        return np.median(np.stack([start,x,b]),axis=0)
    expected = np.column_stack([roots[:,0],*[clip(x) for x in roots[:,1:6].T],.5*(a+b),
                                clip(roots[:,0],peers),clip(roots[:,6]),clip(roots[:,0])])
    with np.load(file) as predictions:
        values = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(donors,predictions['donors'])
        assert predictions['names'].tolist()==NAMES
        report = dict(gap=v.near(expected,values),root_gap=v.near(roots,predictions['roots']))
    choices = branch(a,b,values[:,-1])
    return np.column_stack([p,values]),choices,report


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
    for study in [984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('previous'+str(study))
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
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional)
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,728)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    prior_loss = abs(y-p[:,prior_winner].mean(1))
    by_branch = {}
    a = p[:,labels.index('low979')]
    b = p[:,[labels.index('linear979'),labels.index('uncorrected979')]].mean(1)
    for code,decision in enumerate(('A','B','between')):
        select = (chosen==code)
        mass = weights*select
        by_branch[decision] = dict(wells=int(select.sum()),pairs=int(frame.loc[select,'pair'].nunique()),
                              mass=float(mass.sum()),a=float(mass@abs(a-y)),b=float(mass@abs(b-y)),
                              nominee=float(mass@abs(p[:,-1]-y)),prior=float(mass@prior_loss))
    for k,target in (('nominee',points[-1]),('prior',points[current['winners'][0,1]]),
                    ('a',scores['panels'][key]['groups']['low979']['mae']),
                    ('b',scores['panels'][key]['groups']['endpoint']['mae'])):
        v.near(sum(item[k] for item in by_branch.values()),target)
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,branches=by_branch)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','7de3ec6be6122789c70ced667cc95536814bb52eab00373a431c8a45ce41786d')
    review = json.loads(v.checked(root/'verification.json',
          'a79c6b6a4bae25331b0407bc63f016381510e50881b904367627f11e857d0005').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==992 and scores['issued']==issue_pin
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_calibration.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_calibration_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_calibration_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:82132]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=992,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',pre.pre.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    summary,roots,committee,counts = training(outputs,packets,older,issuer['fit'])
    record['training'] = summary
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[5])
        for files in reversed(packets[:5]):
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        segment = slice(0,11187) if site=='FF' else slice(11187,None)
        n = counts[segment]
        p,chosen,check = forecast(rows,labels,p,outputs[file],roots[segment],committee[segment],n)
        record['forecasts'][site] = check
        labels.extend(NAMES)
        bank = registry(labels)
        record['shared'] = [bank[0][i] for i in shared]
        coverage = 'pair891+pool933' if np.median(n)>=30 else 'old231.dose_ordered+geometry951'
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            record['panels'][key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,
                                          previous,coverage,chosen[keep],bank,shared)
    terms = ['matched','low979','endpoint','midpoint992','cdf992','constant992',
             'no_spread992','linked_only992','linear992']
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
