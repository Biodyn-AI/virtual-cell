"""1016. Rebuild exposures and controls, condition via sample means and replay all scores."""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import erf, expit, logsumexp

ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell')
OUT = ROOT/'analyses/2026-12-19-systems-growth-repeats'
BACKUP = ROOT/'backups/2026-12-06-repeat-study/published_release_copies'
AUDIT = 'defa6e8d5fd44112361b5c0f2e8952f6a2a8521883dd604f3ed12e67b415339a'
READ = ['x0','x1','x2']
NAMES = ['raw','flanks','others','median','heuristic392','population','frequency',
         'linear','boost','middle_boost','one','middle','diagonal','A_only','H_only','repeat1016']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked(path,pin):
    assert digest(path)==pin
    return path


def load(path,pin):
    return json.loads(checked(path,pin).read_text())


def archive(name,pin,manifest):
    directory = BACKUP/(name+'_'+pin[:12])/'data'
    ledger = checked(directory/manifest,pin)
    pins = dict(k.split('  ',1)[::-1] for k in ledger.read_text().splitlines())
    return lambda k:checked(directory/k,pins[k])


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-8)
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def fold(role,s):
    return hashlib.sha256(f'1016-{role}:{s}'.encode()).digest()[7]&3


def reconstruct(site,reference,meta,history,files):
    """Use exposure tuples and per-experiment lookup instead of merged data frames."""
    def prior(suffix):
        return history('2026-12-17-nci-replicates/'+site+'_'+suffix)
    with np.load(prior('schedule.npz')) as z:
        ids = z['ids']
        order = {k:i for i,k in enumerate(ids[:,1])}
        doses = [list(zip(z[k+'u'],*z[k].T)) for k in ('a','b')]
    for phase in ('development','held'):
        with np.load(reference(phase+'/'+site+'_inputs.npz')) as z:
            visits,requests = z['training_ids'],z['ids']
            singles = np.vstack([z['x'][:,:6],z['q'][:,:6]])
        records = np.r_[visits,requests]
        roster = pd.read_csv(reference(phase+'/'+site+'_roster.csv.gz'))
        np.testing.assert_array_equal(requests,roster.center)
        m = len(visits)
        rows = meta.loc[records,['line','first','second','lot1','lot2','experiment','date','plate']]
        curves,queries,days = {},[],{}
        for j,(key,value) in enumerate(zip(rows.itertuples(index=False,name=None),singles)):
            line,a,b,lot1,lot2,ex,date,plate = key
            row = []
            for side,(drug,lot) in enumerate(((a,lot1),(b,lot2))):
                signature = (line,drug,lot,*doses[side][order[records[j]]])
                if j<m:
                    days.setdefault(ex,set()).add(date)
                    record = (date,*value[3*side:3*side+3])
                    assert curves.setdefault(signature,{}).setdefault(ex,record)==record
                else:
                    row.append((signature,ex,date))
            if row:
                queries.append(row)
        counts = np.array([[len({v[0] for k,v in curves.get(sig,{}).items() if k!=ex and v[0]!=date})
                            for sig,ex,date in pair] for pair in queries])
        with np.load(prior(phase+'_history.npz')) as z:
            np.testing.assert_array_equal(z['matched'][:,:,4],counts)
        main = [q[int(x[4]>x[1])] for q,x in zip(queries,singles[m:])]
        high = singles[m:,[1,4]].max(1)>110.
        one = roster.groupby('pair').line.transform('nunique').to_numpy()==1
        for key,mask in [('all',np.ones(len(main),bool)),('high',high),('single_high',one&high)]:
            use = [main[r] for r in np.flatnonzero(mask)]
            a = counts[mask,(singles[m:,4]>singles[m:,1])[mask].astype(int)]
            summary = dict(rows=len(use),other_dates=[int(sum(a>=k)) for k in (1,2,3)],
                both=int(sum((counts[mask]>0).all(1))),drugs=len(set(sig[1] for sig,_,_ in use)),
                dates=len(set(date for _,_,date in use)),schedules=len(set(sig for sig,_,_ in use)),
                exposure_dates=len(set((sig,date) for sig,_,date in use)))
            assert summary==files['coverage'][site+'_'+phase+'_'+key]
        if phase=='development':
            linked = {d:{d} for dates in days.values() for d in dates}
            for dates in days.values():
                union = set.union(*(linked[d] for d in dates))
                for day in union:
                    linked[day] = union
            output = []
            for g,(signature,by_ex) in enumerate(sorted(curves.items())):
                raw = {}
                for date,*v in by_ex.values():
                    raw.setdefault(date,[]).append(v)
                for date in sorted(raw):
                    day = min(linked[date])
                    output.append([g,signature[0],signature[1],date,day,fold('drug',signature[1]),
                                   int(fold('date',day)==0),*np.median(raw[date],0)])
            table = pd.DataFrame(output,columns=['g','line','drug','date','day','fold','hide',*READ])
    return table


def matches(t):
    training,testing = [],[]
    for _,frame in t.groupby('g'):
        key = lambda i:hashlib.sha256(('1016-B:'+t.date.at[i]).encode()).hexdigest()
        visible = sorted(frame.index[frame.hide==0],key=key)
        hidden = sorted(frame.index[frame.hide==1],key=key)
        if hidden:
            testing.extend((i,hidden[0]) for i in visible)
        if len(visible)>1:
            training.extend(zip(visible,visible[1:]+visible[:1]))
    a,b = np.array(sorted(training)).T
    i,j = np.array(sorted(testing)).T
    assert set(t.day.iloc[j]).isdisjoint(t.day.iloc[a])
    return a,b,i,j


def conditional(n,s,r,theta):
    # Conditional on n, the sample mean has covariance V+W/n. Residuals
    # inform the class through their scatter and W, independently of the mean.
    weights,means,between,within = theta
    k,p = means.shape
    probability,location,sigma = [np.zeros((len(n),k)) for _ in range(3)]
    for count in np.unique(n):
        rows = np.flatnonzero(n==count)
        for j in range(k):
            m,v,w = means[j],between[j],within[j]
            level = np.log(weights[j])
            if count:
                z = s[rows]/count-m
                sample = v+w/count
                change = np.linalg.solve(sample,v)
                corrected = m+z@change
                predictive = w+v-v@change
                scatter = r[rows]-s[rows,:,None]*s[rows,None,:]/count
                evidence = (count-1)*np.linalg.slogdet(w)[1]+np.linalg.slogdet(sample)[1]
                level -= .5*(evidence+np.sum(scatter*np.linalg.inv(w),axis=(1,2))+
                              np.sum((z@np.linalg.inv(sample))*z,axis=1))
            else:
                corrected,predictive = m[None,:],w+v
            probability[rows,j] = level
            location[rows,j] = corrected[:,p//2]
            sigma[rows,j] = np.sqrt(2.*predictive[p//2,p//2])
    prob = np.exp(probability-logsumexp(probability,axis=1)[:,None])
    def signed(z):
        return np.sum(prob*erf((z-location)/sigma),axis=1)
    lo,hi = location.min(1)-1.,location.max(1)+1.
    for _ in range(60):
        val = (hi+lo)/2.
        above = signed(val[:,None])>=0
        hi,lo = np.where(above,val,hi),np.where(above,lo,val)
    return np.c_[100.+25.*np.sinh(hi),.5*(1.-signed(np.arcsinh(.4)))]


def inputs(t,raw,i):
    dates = t[t.hide==0].groupby('g').groups
    current = raw[i]
    n = np.zeros(len(i),int)
    median,spread = current.copy(),np.zeros_like(current)
    pooled = np.empty((len(i),2))
    sums,products = np.zeros_like(current),np.empty((len(i),3,3))
    g = t.g.to_numpy()
    for r,a in enumerate(i):
        index = dates[g[a]].to_numpy()
        past = raw[index[index!=a]]
        n[r] = len(past)
        if n[r]:
            median[r] = np.median(past,0)
            spread[r] = np.median(abs(past-median[r]),0)
        middle = raw[index,1]
        pooled[r] = [np.median(middle),(1.+sum(middle>110))/(2.+len(middle))]
        z = np.arcsinh((raw[index]-100.)/25.)
        sums[r],products[r] = z.sum(0),z.T@z
    delta = current-median
    p,q,r = delta.T
    shared = np.where(q>=0.,np.maximum(0.,np.minimum(q,(p+r)/2.)),np.minimum(0.,np.maximum(q,(p+r)/2.)))
    amount = n/(n+3.)/(1.+(spread[:,1]/12.)**2)*(q-shared/2.)
    features = np.c_[current,median,spread,delta,np.log1p(n),amount]
    return features,features[:,[1,4,7,10,12]],(pooled,n+1,sums,products)


def tree(states,key,design):
    raw = np.full(len(design),states[key].item())
    for iteration in range(100):
        nodes = states[key+'_'+str(iteration)]
        ids = np.zeros(len(design),int)
        for _ in range(len(nodes)):
            current = nodes[ids]
            rows = np.flatnonzero(current['is_leaf']==0)
            if not len(rows):
                break
            block = current[rows]
            right = design[rows,block['feature_idx']]>block['num_threshold']
            ids[rows] = np.where(right,block['right'],block['left'])
        assert nodes['is_leaf'][ids].all()
        raw += nodes['value'][ids]
    return raw


def forecasts(site,t,paths,report):
    a,b,i,j = matches(t)
    raw = t[READ].to_numpy()
    x,small,(pooled,n,s,r) = inputs(t,raw,i)
    bank = np.zeros((len(i),16,2))
    simple = np.c_[x[:,1],(x[:,0]+x[:,2])*.5,x[:,4],pooled[:,0],x[:,1]-x[:,-1]]
    bank[:,:5] = np.stack([simple,simple>110.],axis=2)
    bank[:,6] = pooled
    g,folds = t.g.to_numpy(),t.fold.to_numpy()
    for k in range(4):
        train = folds[a]!=k
        test = folds[i]==k
        assert set(t.drug.iloc[i[test]]).isdisjoint(t.drug.iloc[b[train]])
        assert len(set(g[a[train]]))==report['folds'][k]['schedules']
        with np.load(paths[f'{site}_{k}.npz']) as f:
            np.testing.assert_array_equal(f['training'],a[train])
            np.testing.assert_array_equal(f['partners'],b[train])
            np.testing.assert_array_equal(f['checking'],i[test])
            y = raw[b[train],1]
            weights = pd.Series(g[a[train]])
            weights = 1./weights.groupby(weights).transform('size').to_numpy()
            weights /= weights.mean()
            idx = np.argsort(y)
            median = y[idx[np.searchsorted(np.cumsum(weights[idx]),weights.sum()/2.)]]
            bank[test,5] = [median,np.average(y>110.,weights=weights)]
            u = np.c_[np.ones(sum(test)),(x[test]-f['mean'])/f['sd']]
            bank[test,7] = np.c_[u@f['linear0'],expit(u@f['linear1'])]
            for q,(name,features) in enumerate([('boost',x),('middle_boost',small)],8):
                mode = features[test]
                bank[test,q] = np.c_[tree(f,name+'0',mode),expit(tree(f,name+'1',mode))]
            z = np.arcsinh((x[test,:3]-100.)/25.)
            product = z[:,:,None]*z[:,None,:]
            for q,key in enumerate(('one','middle','diagonal','full','full','full'),10):
                theta = tuple(f[key+'_'+suffix] for suffix in ('mass','location','between','within'))
                moments = n[test],s[test],r[test]
                if q==11:
                    moments = n[test],s[test,1:2],r[test,1:2,1:2]
                if q==13:
                    moments = np.ones(len(z)),z,product
                if q==14:
                    moments = n[test]-1,s[test]-z,r[test]-product
                bank[test,q] = conditional(*moments,theta)
    with np.load(paths[site+'.npz']) as file:
        np.testing.assert_array_equal(i,file['A'])
        np.testing.assert_array_equal(j,file['B'])
        assert file['names'].tolist()==NAMES
        error = near(bank,file['bank'])
        saved = file['bank']
    return i,j,saved,error


def paired(case,factors,loss):
    def equal(g):
        _,code,n = np.unique(g,return_inverse=True,return_counts=True)
        return 1./n[code]/len(n)
    weight = equal(case)
    tags,rows = ['point'],[weight@loss]
    codes = []
    for key,vector in zip(('drug','line','source','target'),factors,strict=True):
        levels,index = np.unique(vector,return_inverse=True)
        codes.append(index)
        masks = np.zeros((len(levels),len(case)))
        for k,value in enumerate(levels):
            keep = index!=k
            masks[k,keep] = equal(case[keep])
            tags.append(key+'='+str(value))
        rows.extend(masks@loss)
    rng = np.random.default_rng(1016)
    for _ in range(64):
        copies = np.ones((64,len(weight)),np.int32)
        for v in codes:
            size = max(v)+1
            copies *= rng.multinomial(size,[1./size]*size,64)[:,v].astype(np.int32)
        mass = copies*weight
        total = mass.sum(1)
        valid = total>0
        rows.extend((mass[valid]@loss)/total[valid,None])
    return tags,np.array(rows)


def review(key,t,a,b,bank,report,files):
    members = [(j,) for j in range(15)]+list(itertools.combinations(range(15),2))+[(15,)]
    names = ['+'.join(NAMES[j] for j in pair) for pair in members]
    p = np.stack([bank[:,q].mean(1) for q in members],axis=1)
    y = t.x1.to_numpy()[b]
    outcomes = np.c_[y,y>110.]
    errors = abs(p-outcomes[:,None])
    errors[:,:,1] **= 2.
    case = t.g.to_numpy()[a]
    columns = [t.drug.iloc[a],t.line.iloc[a],t.day.iloc[a],t.day.iloc[b]]
    raw = np.c_[errors[:,:,0],errors[:,:,1],outcomes[:,1],p[:,-1,1]]
    tags,risks = paired(case,columns,raw)
    nd = len(tags)
    assert len(case)==report['rows'] and len(set(case))==report['schedules']
    assert len(risks)-nd==report['draws']==4096-report['empty']
    near(risks[0,-2:],[report['observed_rate'],report['mean_predicted']])
    checks = dict(all=list(range(120)),singles=list(range(15)),
                  conventional=[i for i,q in enumerate(members) if max(q)<10],
                  matched=[i for i,q in enumerate(members[:-1]) if min(q)>=10])
    checks.update({n:[k] for k,n in enumerate(NAMES[:-1])})
    worst = 0.
    for q,r in zip(('mae','brier'),np.split(risks[:,:-2],2,axis=1),strict=True):
        row = report[q]
        near(row['loss'],r[0,-1])
        assert row['rank']==1+sum(r[0,:-1]<r[0,-1])
        with np.load(files[key+'_'+q+'.npz']) as f:
            assert f['names'].tolist()==names and f['omissions'].tolist()==tags
            assert list(checks)==f['labels'].tolist()==list(row['groups'])
            worst=max(worst,near(f['loss'],r))
            saved = f['loss']
            near(f['mean_probability'],pd.DataFrame(p[:,:,1]).groupby(case).mean().mean())
            selected = f['selected']
            for j,(label,eligible) in enumerate(checks.items()):
                idx = selected[:,j]
                assert np.isin(idx,eligible).all()
                error = np.min(r[:,eligible],axis=1)
                near(error,r[np.arange(len(r)),idx])
                # Registered tie order and strict signs use the original float64 summation.
                np.testing.assert_array_equal(idx,np.array(eligible)[np.argmin(saved[:,eligible],axis=1)])
                item = row['groups'][label]
                gain = error-r[:,-1]
                raw_gain = saved[np.arange(len(r)),idx]-saved[:,-1]
                near(gain,raw_gain)
                assert item['winner']==names[idx[0]]
                near([item['gain'],item['loss'],item['worst_deletion']],
                     [gain[0],error[0],gain[1:nd].min()])
                assert item['omissions']==nd-1 and item['nonpositive']==sum(raw_gain[1:nd]<=0)
                near(item['fraction_positive'],np.mean(raw_gain[nd:]>0))
                for level in (.95,.975,.99375):
                    alpha = (1.-level)*50
                    near(item['ci'][str(level)],np.percentile(gain[nd:],[alpha,100.-alpha]))
    event = risks[nd:,-2]
    error = risks[nd:,-1]-event
    return dict(max_loss_gap=worst,omissions=nd-1,draws=len(event),
                events=int(t.x1.iloc[np.unique(b)].gt(110.).sum()),
                descriptive_event_ci=np.percentile(event,[1.25,98.75]).tolist(),
                descriptive_bias_ci=np.percentile(error,[1.25,98.75]).tolist())


def main(issuer,summary):
    assert __debug__
    support = load(OUT/'support.json',AUDIT)
    issue = load(OUT/'issued/issued.json',issuer)
    score = load(OUT/'scores/summary.json',summary)
    assert support['plan']==issue['plan'] and issue['support']==AUDIT and score['issue']==issuer
    checked(Path('docs/systems_growth_repeats_plan.md'),issue['plan'])
    for suffix,pin in [('_data',support['script']),('',issue['code']),('_score',score['code'])]:
        checked(Path('scripts/systems_growth_repeats'+suffix+'.py'),pin)
    old = archive('nci_unmeasured_issued',support['covariates'],'release.sha256')
    history = archive('nci_replicates_historical',support['repeats'],'historical.sha256')
    meta = pd.read_pickle(old('meta.pkl'))
    assert 'response' not in meta and 'PERCENTGROWTH' not in meta
    paths = {k:checked(OUT/'issued'/k,h) for k,h in issue['files'].items()}
    files = {k:checked(OUT/'scores'/k,h) for k,h in score['files'].items()}
    output = dict(study=1016,support=AUDIT,issued=issuer,scores=summary,reviewer=digest(Path(__file__)),
                  max_forecast_gap={},panels={})
    for site in ('FF','FG'):
        t = reconstruct(site,old,meta,history,support['sites'][site])
        filename = site+'_visible.csv.gz'
        visible = pd.read_csv(checked(OUT/filename,support['files'][filename]),
                               dtype={'drug':str,'day':str,'date':str},float_precision='round_trip')
        assert visible.loc[t.hide==1,READ].isna().all().all()
        for col in ('g','line','drug','date','day','fold','hide'):
            np.testing.assert_array_equal(t[col],visible[col])
        near(t.loc[t.hide==0,READ],visible.loc[t.hide==0,READ])
        print(site,'design verified',flush=True)
        design = support['sites'][site]['design']
        i,j,bank,gap = forecasts(site,t,paths,design)
        output['max_forecast_gap'][site] = gap
        print(site,'forecast verified',gap,flush=True)
        for view,keep in [('all',np.ones(len(i),bool)),('high',t.x1.iloc[i].to_numpy()>110.)]:
            key = site+'_'+view
            a,b = i[keep],j[keep]
            ref = design[view]
            assert ref['rows']==len(a) and ref['schedules']==len(set(t.g.iloc[a]))
            assert ref['target_components']==len(set(t.day.iloc[b]))
            assert ref['source_components']==len(set(t.day.iloc[a]))
            summary_panel = review(key,t,a,b,bank[keep],score['panels'][key],files)
            print(key,summary_panel,flush=True)
            output['panels'][key] = summary_panel
    passed = {}
    for test in ('all','middle'):
        passed[test] = all(t['ci']['0.99375'][0]>0 and t['nonpositive']==0 for panel in score['panels'].values()
                           for t in (panel['mae']['groups'][test],panel['brier']['groups'][test]))
    assert score['passed']==passed
    output['passed'] = passed
    path = OUT/'verification.json'
    with path.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
        out.write('\n')
    print(digest(path))


if __name__=='__main__':
    main(*sys.argv[1:])
